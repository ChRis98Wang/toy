"""Teacher-free sampling, packed PPO and guarded updates on CPU."""
import sys
from types import SimpleNamespace

import pytest
import torch

from . import distill_loss, distill_ppo, distill_rollout, k_guard
from .distill_policy import JointStudent
from .distill_protocol import K_INPUTS, prepare_actions, protocol_config
from .spatial_actor import install
from .test_candidate_risk import geometry  # noqa: F401
from .train import make_optimizer


MIX = ("A", "B", "C", "D", "E", "F", "H", "M", "I")


def _student(mode):
    if mode in ("legacy", "sync"):
        return JointStudent(sync_read=mode == "sync")
    model = JointStudent("m" if mode == "M" else "small", sync_read=True, foot_memory=True,
                         future_risk=True, adaptive_distill=True,
                         plan_frequency=3.2 if mode in ("B", "E") else None, locked_plan=mode == "E")
    if mode in MIX:
        variant = "H" if mode in ("M", "I") else mode
        prepare_actions(model, protocol_config(variant, {}, False), 3.2)
        if mode == "I":
            model.enable_risk_windows()
            model.enable_risk_field("future")
            model.enable_sweep(restore=True)
    elif mode == "unlocked":
        model.enable_candidates(3.2)
    else:
        model.enable_risk_windows()
        model.enable_risk_field("future")
        install(model, 3.2, "full" if mode == "motion" else mode, motion_k=mode == "motion")
    return model


def _simulation(geometry, monkeypatch, model, data):
    """Replay staggered sensor deliveries and one lane reset. No planner or teacher."""
    n = data["done"].shape[1]
    geometry.toys = []
    geometry.hm = SimpleNamespace(query=geometry.hm.query, toy_margin=torch.ones(2, 2), h=torch.zeros(2, 2),
                                  ox=-1., oy=-1., res=2., nx=2, ny=2)
    position = torch.zeros(n, 3)
    pose = (position, torch.eye(3).repeat(n, 1, 1), position)
    camera = SimpleNamespace(visual=SimpleNamespace(episodes=SimpleNamespace()))

    def capture(p, rotation, v, reset, tick, **kwargs):
        fresh = data["fresh"][tick]
        camera.fresh_device_ids = fresh.nonzero().flatten()
        camera.fresh_ids = camera.fresh_device_ids.tolist()
        camera.depth_age_s = data["depth_age_s"][tick]
        return data["depth"][tick], fresh

    camera.capture = capture
    monkeypatch.setitem(sys.modules, __package__ + ".distill_camera",
                        SimpleNamespace(ToyCamera=lambda *a, **k: camera))
    monkeypatch.setattr(distill_rollout, "_physical_dr", lambda legs: {})
    monkeypatch.setattr(distill_rollout, "_vision_dr", lambda *a: {})
    off = torch.zeros(n, dtype=torch.bool)
    z = torch.zeros(n)
    info = dict(goal=off, fall=off, outside=off, timeout=off, numeric_reset=off, toy_events=z,
                toy_event_severity_delta=z, episode_toy_events=z, episode_peak_toy_force_n=z + 180.,
                toy_contact_s=z, step_dx_m=z, step_closing_m=z, leg_toy_peak_n=torch.full((n, 4), 180.),
                measured_q=model.home.expand(n, 12), teacher_risk=None, foothold_delta=None,
                foothold_valid=None, candidate_world=None, landing_error_world=None)
    legs = SimpleNamespace(task=geometry, sensor_history=object(), dynamics=SimpleNamespace(intensity=z + 1.),
                           plan_inputs=lambda: (None, pose), policy_state=lambda: None, did_reset=False,
                           feedback=SimpleNamespace(cmd_ticks=off.long()), transition={"done": off},
                           wheel_peak_n=torch.full((n, 2), 180.), body_peak_n=z + 180., info=info,
                           external_block=off, commands=[])

    if getattr(model.spatial_actor, "wheel_risk", False):
        legs.wheel_assembly_peak_n = legs.wheel_peak_n

    def step(command):
        done = data["done"][len(legs.commands)]
        legs.did_reset = bool(done.any())
        legs.last_reset_ids = done.nonzero().flatten()
        legs.transition["done"] = info["fall"] = done
        legs.target = command
        legs.commands.append(command)

    def sensors(*args, **kwargs):
        tick = min(len(legs.commands), len(data["done"]) - 1)
        return {k: data[k][tick] for k in ("proprio", "command")}

    env = SimpleNamespace(num_envs=n, legs=legs, device="cpu", step=step, step_dt=.02, rejected=set())
    return env, sensors


@pytest.mark.parametrize("mode", ["legacy", "sync", "unlocked", *MIX, *K_INPUTS, "motion"])
def test_teacher_free_update(geometry, monkeypatch, mode):
    from .test_distill_d_replay import FootMemoryReplayTest

    fixture = FootMemoryReplayTest()
    fixture.setUp()
    model = _student(mode).eval()
    model.critic.requires_grad_(True)
    env, sensors = _simulation(geometry, monkeypatch, model, fixture.batch)
    cfg = distill_ppo.PPOConfig(weight=1., epochs=1, std=.02)
    stream = distill_rollout.Stream(env, None, model, 2, "v25", ppo=cfg, rl_only=True,
                                    fast_distill=True, heavy_probability=.7)
    stream._sensors = sensors
    stream.set_rl_roles(2)
    if stream.locked_candidates:
        model.foothold_points(stream.state)[:, 0] = torch.tensor([.3425, .16615, 1., .25])
    initial, batch, stats = stream.collect(9, 0, 0.)
    assert stats["teacher_fraction"] == 0. and not batch["takeover"].any()
    assert not {"teacher", "teacher_risk", "foothold_delta", "foothold_valid", "candidate_world",
                "landing_error_world", "candidate_goal", "adaptive_distill"}.intersection(batch)
    assert torch.equal(batch["done"], fixture.batch["done"])
    mask = distill_ppo.policy_mask(batch)
    assert mask.sum() == 18 and torch.equal(mask, stream.ppo_lanes.expand_as(mask))
    assert torch.equal(batch["action"][~mask], batch["issued_mean"][~mask])
    assert not torch.equal(batch["action"][mask], batch["issued_mean"][mask])
    torch.testing.assert_close(torch.stack(env.legs.commands), model.decode(batch["action"]))
    torch.testing.assert_close(batch["reward"], -.255 - 4. * batch["done"])
    if mode in MIX and mode != "A":
        assert "issued_point_logprobs" in batch and not batch["point_active"][~mask].any()
        if mode != "C":  # latest-only ignores the preloaded historical support
            assert batch["point_active"].any()
    else:
        assert "issued_point_logprobs" not in batch
        if mode == "A":
            assert "explore_lane" in batch and stream.camera.stationary_history

    model.train()
    if model.plan_action is not None:
        model.plan_action.predictor.requires_grad_(False)
    opt = make_optimizer(model, lr=1.e-5)
    motion = mode == "motion"
    if motion:
        k_guard.separate_risk_group(opt, model)
    actor = model.actor.module[0].weight
    before = actor.detach().clone()
    metrics = distill_loss.update_student(
        model, opt, initial, batch, 2, ppo=cfg, rl_only=True, imitation_scale=0., heads=None,
        stable_k=stream.spatial_actor, early_warning=stream.spatial_actor, motion_k=motion, audit_history=motion)
    assert metrics["student_updates"] == 1 and metrics["ppo_samples"] == 18
    assert metrics["ppo_exact_kl_before"] < 1.e-5
    assert 0. < metrics["ppo_exact_kl_after"] <= cfg.target_kl
    assert not torch.equal(before, actor)
    if model.plan_action is not None:
        assert all(p.grad is None for p in model.plan_action.predictor.parameters())
        assert any(p.grad is not None and p.grad.abs().max() > 0. for p in model.plan_action.mapper.parameters())
    if model.future_risk is not None:
        assert metrics["future_risk_samples"] > 0
    if motion:
        assert metrics["ppo_history_audited"] and metrics["ppo_guard_kl_after"] <= cfg.target_kl
