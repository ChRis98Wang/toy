"""K samples joint commands only. Exercise the real collector and CPU replay."""
from copy import deepcopy
import sys
from types import SimpleNamespace

import pytest
import torch

from . import distill, distill_loss, distill_ppo, distill_rollout
from .distill_navigation import NavigationPackets
from .distill_policy import JointStudent
from .mix_i import impact_costs
from .mix_i_dr import OpticalStress
from .packed import packed_replay
from .test_candidate_risk import geometry  # noqa: F401
from .test_foot_local import _clock
from .test_footprint_tof import _scene


@pytest.fixture
def collected(geometry, monkeypatch, request):
    from .spatial_actor import NEW_COLUMNS, WINDOW_WIDTH, install

    torch.manual_seed(27)
    n = 5
    cfg = distill_ppo.PPOConfig(epochs=1)
    model = JointStudent(sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True)
    model.enable_risk_windows()
    model.enable_risk_field("future")
    variant = getattr(request, "param", None)
    mode = variant if variant in ("memory", "concat", "map-concat", "wheel-risk") else "full"
    motion = getattr(request, "motion_k", False)
    if motion:
        mode = variant
    install(model, 3.2, mode, motion_k=motion)
    with torch.no_grad():
        # A fresh migration zeros these columns, hiding replay misalignment.
        if model.risk_writer is not None:
            model.risk_writer.weight.normal_(0., .1)
        elif not motion:
            width = NEW_COLUMNS if mode == "full" else WINDOW_WIDTH
            model.actor.module[0].weight[:, -width:].normal_(0., .02)
    model.eval()
    geometry.toys = []
    geometry.hm = SimpleNamespace(query=geometry.hm.query, toy_margin=torch.ones(2, 2), h=torch.zeros(2, 2),
                                  ox=-1., oy=-1., res=2., nx=2, ny=2)
    position = torch.zeros(n, 3)
    pose = (position, torch.eye(3).repeat(n, 1, 1), position)
    depth, gravity, _ = _scene(block=(.8, .2, .04))
    camera = SimpleNamespace(visual=SimpleNamespace(episodes=SimpleNamespace()))
    off = torch.zeros(n, dtype=torch.bool)
    z = torch.zeros(n)

    def capture(p, rotation, v, reset, tick, **kwargs):
        fresh = tick % 5 == 0
        camera.fresh_ids = list(range(n)) if fresh else []
        camera.fresh_device_ids = torch.tensor(camera.fresh_ids, dtype=torch.long)
        camera.depth_age_s = z + (tick % 5) * .02
        return depth.repeat(n, 1, 1), ~off if fresh else off

    camera.capture = capture
    monkeypatch.setitem(sys.modules, __package__ + ".distill_camera",
                        SimpleNamespace(ToyCamera=lambda *a, **k: camera))
    monkeypatch.setattr(distill_rollout, "_physical_dr", lambda legs: {})
    monkeypatch.setattr(distill_rollout, "_vision_dr", lambda *a: {})
    contact = off[:, None].expand(n, 4)
    info = dict(goal=off, fall=off, outside=off, timeout=off, toy_events=z, toy_event_severity_delta=z,
                episode_toy_events=z, episode_peak_toy_force_n=z + 180., toy_contact_s=z, step_dx_m=z,
                step_closing_m=z,
                leg_toy_peak_n=torch.full((n, 4), 180.), measured_q=model.home.expand(n, 12),
                foothold_valid=~contact, foothold_delta=torch.zeros(n, 4, 2), landing_rotation=pose[1][:, :2],
                landing_error_world=torch.full((n, 4, 2), .08))
    legs = SimpleNamespace(task=geometry, sensor_history=object(), dynamics=SimpleNamespace(intensity=z + 1.),
                           plan_inputs=lambda: (None, pose), policy_state=lambda: None, phase=z,
                           prev=None, route=None, held=None, remaining=None, did_reset=False,
                           feedback=SimpleNamespace(cmd_ticks=off.long()), transition={"done": off},
                           wheel_peak_n=torch.full((n, 2), 180.), body_peak_n=z + 180., info=info,
                           external_block=off)

    if mode == "wheel-risk":
        # Isolated housing strike. Tire-only telemetry must remain zero.
        legs.wheel_peak_n.zero_()
        legs.wheel_assembly_peak_n = torch.tensor([[180., 0.]]).expand(n, 2)

    def step(command):
        legs.target = command
        info["foot_contact"] = contact if not legs.phase.any() else ~contact
        legs.phase = legs.phase + .064

    def plan(*args):
        return model.home.expand(n, 12), None, ~contact if not legs.phase.any() else contact, ~contact

    def sensors(*args, **kwargs):
        proprio = _clock(legs.phase)
        proprio[:, 3:6] = gravity
        return dict(proprio=proprio, command=torch.tensor([1., .1, 0., 1., 12.]).repeat(n, 1))

    env = SimpleNamespace(num_envs=n, legs=legs, device="cpu", step=step, step_dt=.02, rejected=set())
    stream = distill_rollout.Stream(env, SimpleNamespace(plan_step=plan), model, 2, "v25",
                                    ppo=cfg, precision_distill=True, fast_distill=True, heavy_probability=.7)
    stream._sensors = sensors
    stream.wheel_impact = True
    stream.motion_k = motion
    phase = "warmup" if getattr(request, "param", None) == "warmup" else "late"
    beta = .8 if phase == "warmup" else 0.
    stream.set_mix_i(SimpleNamespace(phase=phase, beta=beta), 2)
    assert camera.stationary_history and isinstance(stream.navigation, NavigationPackets)
    assert isinstance(camera.stress, OpticalStress)
    assert camera.visual.episodes.light_probability == pytest.approx(.3)
    assert not legs.student_landing_labels and not legs.spatial_v2

    return model, cfg, *stream.collect(6, 0, beta)


@pytest.mark.parametrize("collected", ["warmup"], indirect=True)
def test_warmup_collects_deterministic_student_lanes_without_exploration(collected):
    _, _, _, batch, stats = collected
    assert stats["teacher_fraction"] == pytest.approx(.8)
    assert stats["domain"]["mix_i_ppo_fraction"] == 0.
    assert not distill_ppo.policy_mask(batch).any()
    assert (~batch["takeover"]).sum() == 6


@pytest.mark.parametrize("collected", ["late", "memory", "concat", "map-concat", "wheel-risk"], indirect=True)
def test_k_rollout_preserves_sensor_timing_and_joint_likelihood(collected):
    model, cfg, initial, b, stats = collected
    n = len(initial)
    assert stats["teacher_fraction"] == 0 and stats["domain"]["mix_i_ppo_fraction"] == pytest.approx(.6)
    assert not any(key.startswith(("point_", "student_landing_")) for key in b)
    assert not {"liftoff", "candidate_goal", "query_pose", "candidate_world", "field_cost"}.intersection(b)
    assert b["candidate_clear"].shape == (6, n, 4, 49) and b["terrain_target"].shape == (6, n, 324)
    assert b["field_features"].shape == (6, n, 12) and b["field_features"].dtype == torch.float32
    # Deliberately miss the teacher's plan. Only real impacts and time cost accrue.
    assert b["landing_observed"].any()
    assert "mix_i_point_draws" not in stats["domain"]
    torch.testing.assert_close(b["reward"], torch.full_like(b["reward"], -.005 - .1 - .05 - .1))
    if model.replay_forecasts:
        writes = b["risk_write_frames"]
        assert writes.shape == (2, n, 32) and not writes[0].any() and writes[1].any()
    if model.spatial_actor.map_history:
        assert b["map_read"].shape == (6, n, model.spatial_actor.map_width) and b["map_read"].isfinite().all()
        if model.spatial_actor.wheel_risk:
            assert b["field_target_frames"].shape == (2, n, 3, 32, 24)
            assert not b["wheel_peak_n"].any() and b["wheel_assembly_peak_n"].max() == 180.
        assert "risk_write_frames" not in b
    replay = packed_replay(model, initial, b, frames=2, cuts=[])
    mean = replay["mean"]
    p = replay["risk_windows"]
    torch.testing.assert_close(b["issued_lead80"], p[:, :, 2, :, 1] - p[:, :, 1, :, 1],
                               rtol=1.e-4, atol=5.e-6)
    mask = distill_ppo.policy_mask(b)
    torch.testing.assert_close(mean[~mask], b["action"][~mask], rtol=1.e-4, atol=5.e-6)
    # Old K recordings have no issued_mean. Compare only the two actual
    # deterministic lanes and exclude all sampled exploratory commands.
    from .distill_loss import _replay_inputs
    from .k_motion_effect import action_effects
    det = b["valid"] & ~b["takeover"] & ~b["ppo_lane"]
    effects = action_effects(model, initial, _replay_inputs(model, b), det, b["leg_toy_peak_n"],
                             b["action"], field_targets=b["field_target_frames"])
    assert effects["action_probe_steps"] == 12
    assert effects["action_probe_replay_max_rad"] < 1.e-5
    assert (mean[mask] - b["action"][mask]).abs().max() > .01
    b.update(distill_ppo.prepare(model, b, int(mask.sum()), cfg))
    _, result = distill_ppo.loss_sums(model, mean, b, cfg)
    assert abs(result["ppo_approx_kl"]) < 1.e-5
    with pytest.raises(ValueError, match="joint-only"):
        distill_ppo.loss_sums(model, mean, b, cfg, torch.zeros_like(b["logp"]))


@pytest.mark.parametrize("early_warning", [False, True])
def test_final_k_update_ignores_teacher_motion_and_touchdown_but_still_trains(collected, early_warning):
    model, cfg, initial, batch, _ = collected
    batch["adaptive_distill"] = batch["valid"]
    moved = dict(batch, teacher=batch["teacher"] + .2, foothold_delta=batch["foothold_delta"] + .05,
                 landing_error_world=batch["landing_error_world"] - .15)

    def update(b, scale):
        trial = deepcopy(model).train()
        trial.critic.requires_grad_(True)
        opts = SimpleNamespace(device="cpu", lr=1.e-5, terrain_weight=.02, risk_weight=0., foothold_weight=.01)
        optimizer, heads = distill._training_modules(trial, opts, SimpleNamespace(risk_mix=0.))
        result = distill_loss.update_student(
            trial, optimizer, initial, b, 2, heads=heads, swing_weight=2., delta_weight=.3,
            ppo=cfg, precision_distill=True, imitation_scale=scale, early_warning=early_warning)
        assert ("lead80_loss" in result) == early_warning
        # No clean lead in this fixture. All limbs already have 180 N peaks.
        assert result["lead80_samples"] == 0 and "lead80_recall" not in result
        assert result["student_updates"] == 1 and result["ppo_samples"] == 18
        assert abs(result["ppo_approx_kl"]) < 1.e-5 and result["risk_field_loss"] > 0.
        assert trial.spatial_actor.weight.grad.norm() > 0.
        assert (heads.foothold[0].weight.grad is None) == (scale == 0.)
        return trial.state_dict(), result

    first, a = update(batch, 0.)
    second, b = update(moved, 0.)
    assert a["joint_loss"] != b["joint_loss"] and a["landing_plan_loss"] != b["landing_plan_loss"]
    assert a["loss"] == b["loss"]
    torch.testing.assert_close(first, second, rtol=0., atol=0.)
    _, c = update(batch, .42)
    _, d = update(moved, .42)
    assert c["loss"] != d["loss"]


def test_joint_only_costs_do_not_require_teacher_or_point_labels():
    peaks = torch.tensor([[.5, 60., 180., 420.]])
    batch = dict(valid=torch.ones_like(peaks, dtype=torch.bool), body_peak_n=peaks,
                 wheel_peak_n=torch.stack((torch.zeros_like(peaks), peaks), -1))
    costs = impact_costs(batch, track_landing=False)
    assert set(costs) == {"impact_hard", "impact_excess", "rear_contact"}
    torch.testing.assert_close(sum(costs.values()), torch.tensor([[0., .04, .25, .30]]))
    del batch["wheel_peak_n"]
    with pytest.raises(ValueError, match="wheel peaks"):
        impact_costs(batch, track_landing=False)
