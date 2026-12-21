"""Trace deploy context from the Lab solver to the actual timed WM network."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(not (Path(__file__).parents[1] / "assets/t1.xml").is_file(),
                    reason="requires a locally supplied T1 MJCF")
def test_cat_deploy_dr_at_fit_and_imagined_network_inputs(monkeypatch):
    pytest.importorskip("isaaclab")
    from qyro_t1.lab_env import LabEnv
    from t1.learner import Learner
    from t1.physics_wm import LATENT
    from t1.train import stack
    from t1.warmup import ModelReplay
    from tools.cat_diagnostics import dr_probe

    args = SimpleNamespace(device="cpu", num_envs=2, gait="cat-smooth", dr_profile="deploy",
                           continue_on_contact=True, limit_n=.5, waypoint_mode="fan",
                           lab_graph=False, physics_wm="timed")
    env = LabEnv(args, seed=101, count=8, warming=False)
    try:
        env.reset()
        legs = env.legs
        legs.task.event_weight = 3.75
        legs.task.contact_cost_scale = 1.
        rows, contexts = [], []
        for t in range(8):
            if t == 3:
                env.episode_length_buf[0] = env.max_episode_length - 1
            # A distinct switch time identifies each of the three episodes.
            legs.feedback.cmd_ticks[:] = torch.tensor([2 if t < 4 else 3, 4])
            contexts.append(legs.dynamics.physics_context().clone())
            env.step(torch.zeros(2, 12))
            rows.append(legs.transition)
    finally:
        env.close()

    batch = stack(rows)
    assert batch["done"][3, 0] and not torch.equal(contexts[3][0], contexts[4][0])
    agent = Learner(legs.task, "cpu", hidden=32, physics_mode="timed")
    agent.wm_batch = 16  # Include every transition, including the timeout.
    wm = agent.wm
    replay = ModelReplay().append(batch)
    agent._update_world_model(replay)  # The output layer starts at zero.
    # The diagnostic runs before fitting the next batch. No RunningNorm,
    # parameter, gradient or training RNG change is allowed.
    snapshot = {k: v.clone() for k, v in wm.state_dict().items()}
    rng = torch.get_rng_state()
    wm.zero_grad(set_to_none=True)
    probe = dr_probe(agent, batch, 25)
    assert probe["wm_probe_n"] == 2
    assert probe["wm_probe_dyn1"] != probe["wm_probe_swapped_dr_dyn1"]
    assert torch.equal(rng, torch.get_rng_state())
    torch.testing.assert_close(wm.state_dict(), snapshot, atol=0., rtol=0.)
    assert all(p.grad is None for p in wm.parameters())
    seen = []
    wm.net.register_forward_pre_hook(lambda _, xs: seen.append(xs[0].detach()[:, wm.in_dim:]))
    expected = wm.drive.encode(torch.stack(contexts).flatten(0, 1)).detach()
    encodes = []
    wm.drive.encoder.register_forward_pre_hook(lambda _, xs: encodes.append(xs[0].shape[0]))
    fit = agent._update_world_model(replay)
    assert len(seen) == 8 and encodes == [16]
    assert torch.isfinite(fit["wm_dr_encoder_grad"]) and fit["wm_dr_encoder_grad"] > 0
    assert fit["wm_dr_latent_std"] > 0
    assert fit["wm_full_starts"] == (batch["dr_intensity"] > .5).sum()
    assert fit["wm_weak_starts"] + fit["wm_full_starts"] == 16
    # The first call uses shuffled real starts. Match the episode using its
    # independently set delay, so a post-reset context on the timeout fails.
    delay = torch.tensor([[.4, .8]] * 4 + [[.6, .8]] * 4).flatten()
    torch.testing.assert_close(seen[0][:, -1].sort().values, delay.sort().values)
    for key in delay.unique():
        actual = seen[0][seen[0][:, -1] == key, :LATENT]
        torch.testing.assert_close(actual, expected[delay == key])

    # Give the Actor identical observations but opposite sides of a reset
    # as the two physical contexts. Both must stay fixed for all 32 steps.
    live = stack([rows[3]])
    for key in ("dr_physics", "dr_delay", "dr_prev_target", "wheel_params"):
        live[key][0, 1] = batch[key][4, 0]
    live["remaining"].fill_(18.)  # Avoid a timeout on the very first imagined action.
    for value in (*live["s"], live["prev_action"], live["phase"], live["route"],
                  live["held"], live["contact"]):
        value[:, 1].copy_(value[:, 0])
    for key in ("dr_intensity", "dr_bias", "dr_obs_delay"):
        live[key].zero_()
    starts = torch.tensor([1, 0])
    monkeypatch.setattr(agent, "_starts", lambda batch: starts)
    agent.imagination_microbatch = 2
    observations = []
    agent.policy.register_forward_pre_hook(lambda _, xs: observations.append(torch.cat(xs, -1).detach()))
    seen.clear()
    expected = wm.drive.encode(torch.stack([contexts[4][0], contexts[3][0]])).detach()
    assert not torch.equal(expected[0], expected[1])
    encodes.clear()
    wm.zero_grad(set_to_none=True)
    stats = agent._update_policy_and_critic(live)
    assert len(seen) == 32 and encodes == [2]
    assert observations[0].shape == (2, 396)
    torch.testing.assert_close(observations[0][0], observations[0][1])
    for features in seen:
        torch.testing.assert_close(features[:, :LATENT], expected)
        torch.testing.assert_close(features[:, -1], torch.tensor([.6, .4]))
    assert torch.isfinite(stats["policy_grad"]) and stats["policy_grad"] > 0
    assert all(p.grad is None for p in wm.parameters())


@pytest.mark.skipif(not (Path(__file__).parents[1] / "assets/t1.xml").is_file(),
                    reason="requires a locally supplied T1 MJCF")
def test_transfer_c_copies_trained_heads_but_keeps_new_wm_and_optimizers():
    from t1.gait import gait_settings
    from t1.learner import Learner
    from t1.task import Task
    from tools.strict_timed import init_from

    settings = gait_settings("cat-smooth")
    task = Task("cpu", toys=0, dr_profile="deploy", waypoint_mode="fan", **settings)
    old = Learner(task, "cpu", hidden=1024, physics_mode="baseline")
    old._add_contact_risk().positives.fill_(256)
    new = Learner(task, "cpu", hidden=1024, physics_mode="timed")
    before = {name: value.clone() for name, value in new.wm.state_dict().items()}
    ck = dict(learner=old.state_dict(), hidden=1024, wheel_kd=.5, task=settings)
    assert not init_from(new, SimpleNamespace(kd=.5, settings=settings), ck, transfer_c=True)
    for key in ("policy", "critic", "contact_risk", "fpm"):
        torch.testing.assert_close(new.models[key].state_dict(), old.models[key].state_dict(), atol=0., rtol=0.)
    assert old.wm.net[0].in_features == 312 and new.wm.net[0].in_features == 405
    torch.testing.assert_close(new.wm.state_dict(), before, atol=0., rtol=0.)
    assert not any(optimizer.state for optimizer in new.optimizers.values())


@pytest.mark.skipif(not (Path(__file__).parents[1] / "assets/t1.xml").is_file(), reason="private MJCF")
def test_deploy_rejects_inward_rear_hubs_only_at_spawn():
    pytest.importorskip("isaaclab")
    from qyro_t1.lab_env import LabEnv

    args = SimpleNamespace(device="cpu", num_envs=2, gait="cat-smooth", dr_profile="deploy",
                           continue_on_contact=True, limit_n=.5, waypoint_mode="fan",
                           lab_graph=False, physics_wm="timed")
    env = LabEnv(args, seed=101, count=8, warming=False)
    try:
        env.reset()
        legs = env.legs
        dr = legs.dynamics
        ctx = dr.physics_context().clone()
        dr.init_leg.zero_()
        dr.init_leg[:, 6] = torch.tensor([-.16, .16])
        dr.init_leg[:, 9] = -dr.init_leg[:, 6]
        legs.reset(torch.arange(2))
        assert dr.hub_guard.tolist() == [True, False]
        torch.testing.assert_close(legs.qpos[0], legs.initial.reshape(-1))
        assert dr.init_leg[0].abs().max() == 0
        torch.testing.assert_close(dr.init_leg[1, [6, 9]], torch.tensor([.16, -.16]))
        torch.testing.assert_close(legs.qvel[:, dr.wheel_dofs], dr.init_wheel)
        torch.testing.assert_close(dr.physics_context(), ctx)
        safe = legs.qpos[1].clone()
        legs.reset(torch.tensor([0]))
        assert not dr.hub_guard.any()
        torch.testing.assert_close(legs.qpos[1], safe)
    finally:
        env.close()
