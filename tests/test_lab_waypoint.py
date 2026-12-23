"""Waypoint collection across a partial reset with the Lab 3.1 MJWarp backend."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(not (Path(__file__).parents[1] / "assets/t1.xml").is_file(),
                    reason="requires a locally supplied T1 MJCF")
def test_lab_waypoint_rollout_keeps_pre_reset_risk_and_physics():
    pytest.importorskip("isaaclab")
    from qyro_t1.lab_env import LabEnv
    from t1.physics_context import PHYSICS_DIM

    args = SimpleNamespace(device="cpu", num_envs=2, gait="cat-smooth", dr_profile="deploy",
                           continue_on_contact=True, limit_n=.5, waypoint_mode="fan",
                           lab_graph=False, physics_wm="timed")
    env = LabEnv(args, seed=101, count=8, warming=False)
    try:
        env.reset()
        legs = env.legs
        assert legs.task.smooth and legs.task.risk_feedback
        assert legs.held.shape == (2, 4, 7)
        assert legs.spawns is None
        episode = legs.dynamics.physics_context()
        assert episode.shape == (2, PHYSICS_DIM)
        previous = legs.feedback.previous_target.clone()
        torch.testing.assert_close(previous, legs.task.gait.reference(legs.phase))
        route = legs.route.clone()

        # Lane 0 times out now. Lane 1 keeps the former target for all five ticks.
        env.episode_length_buf[0] = env.max_episode_length - 1
        legs.feedback.cmd_ticks[:] = torch.tensor([2, 5])
        env.step(torch.full((2, 12), .01))
        row = legs.transition
        assert "hard_hit" not in row and "hard_hit_cost" not in legs.info
        assert row["done"].tolist() == [True, False]
        assert row["toy_gaps"].shape == (2, 3)
        assert torch.equal(row["toy_hit"], legs.info["first_toy_substep"] > 0)
        assert not legs.info["toy_termination"].any()
        assert row["wheel_toy_hit"].shape == (2, 2, 4)
        torch.testing.assert_close(row["route"], route)
        torch.testing.assert_close(row["dr_delay"], torch.tensor([[.4], [1.]]))
        torch.testing.assert_close(row["dr_prev_target"], previous)
        torch.testing.assert_close(env.sim.data.ctrl[1], previous[1])
        torch.testing.assert_close(row["dr_physics"], episode)
        refreshed = legs.dynamics.physics_context()
        assert not torch.equal(refreshed[0], episode[0])
        torch.testing.assert_close(refreshed[1], episode[1])

        # The new episode sees the new context with no alias into the prior row.
        env.step(torch.zeros(2, 12))
        torch.testing.assert_close(legs.transition["dr_physics"], refreshed)
        torch.testing.assert_close(row["dr_physics"], episode)
        legs.task.physics_wm = False
        env.step(torch.zeros(2, 12))
        assert "dr_physics" not in legs.transition
    finally:
        env.close()


@pytest.mark.skipif(not (Path(__file__).parents[1] / "assets/t1.xml").is_file(), reason="private MJCF")
@pytest.mark.parametrize("model", ["gap", "closing"])
def test_hard_hit_uses_one_control_step_peak_including_last_tick(monkeypatch, model):
    pytest.importorskip("isaaclab")
    from qyro_t1.lab_env import LabEnv
    from t1.train import stack, statistics

    gait = "trot-precision" if model == "closing" else "cat-smooth"
    args = SimpleNamespace(device="cpu", num_envs=2, gait=gait, dr_profile="deploy",
                           continue_on_contact=True, limit_n=.5, waypoint_mode="fan",
                           lab_graph=False, physics_wm="timed")
    env = LabEnv(args, seed=101, count=8, warming=False)
    try:
        env.reset()
        legs = env.legs
        task = legs.task
        task.hard_hit_weight, task.contact_cost_scale = 2., .25
        task.hard_hit_model = model
        task.risk_feedback = False  # Measured cost never depends on the learned mix.
        fast = legs.fast_contacts
        consume = fast.consume
        assert env.physics_dt == .004 and env.cfg.decimation == 5
        # Inject per-tick maxima at the Warp/Torch boundary. Lane 0 impacts on
        # both sides of a control boundary. Lane 1 times out on exactly 60 N.
        forces = iter([[0., 60.]] * 4 + [[61., 60.], [62., 0.]] + [[0., 0.]] * 9)

        def inject(tick, guard, episodes):
            peak = torch.tensor(next(forces))
            fast.body_peaks.zero_()[:, 6] = peak
            fast.toy_peaks.zero_()[:, 0] = peak
            return consume(tick, guard, episodes)

        monkeypatch.setattr(fast, "consume", inject)
        env.episode_length_buf[1] = env.max_episode_length - 1
        rows, infos = [], []
        for _ in range(3):
            env.step(torch.zeros(2, 12))
            row, info = legs.transition, legs.info
            rows.append(row)
            infos.append(info)
            base, *_ = task.reward(row["s"], row["next_s"], row["action"], row["prev_action"],
                                   row["phase"], row["contact"], row["next_contact"],
                                   prev_residual=row["prev_residual"], remaining=row["remaining"],
                                   route=row["route"], held=row["held"], sweep=True)
            torch.testing.assert_close(row["reward"], base - info["toy_collision_cost"]
                                       - info["contact_risk_cost"] - info["hard_hit_cost"])
        batch, info = stack(rows), stack(infos)
        assert batch["hard_hit"].dtype == torch.float32
        assert batch["hard_hit"].tolist() == [[1., 0.], [1., 0.], [0., 0.]]
        assert info["first_toy_substep"][:, 0].tolist() == [5, 1, 0]
        assert info["toy_events"][:, 0].tolist() == [1, 0, 0]
        assert info["episode_peak_toy_force_n"][:, 0].tolist() == [61., 62., 62.]
        assert batch["done"][0].tolist() == [False, True]
        metrics = statistics(task, batch, info)
        assert metrics["hard_hit_rate"] == pytest.approx(2 / 6)
        assert metrics["hard_hit_cost"] == pytest.approx(1 / 6)
        if model == "closing":
            from t1.learner import Learner
            agent = Learner(task, "cpu", hidden=16, physics_mode="timed")
            fitted = agent._fit_contact_risk(batch)
            assert fitted["hard_risk_samples"] == 3
            assert fitted["hard_risk_positives"] == 2 and fitted["hard_risk_negatives"] == 1
            assert torch.isfinite(fitted["hard_risk_bce"])
    finally:
        env.close()


@pytest.mark.skipif(not (Path(__file__).parents[1] / "assets/t1.xml").is_file(), reason="private MJCF")
def test_lab_batched_replay_updates_clock_resets_and_delays(monkeypatch):
    pytest.importorskip("isaaclab")
    from qyro_t1.lab_env import LabEnv
    import warp as wp

    # Drive the real solver on CPU, substituting a callable only for the
    # graph runtime. Check that the Lab clock follows all five device ticks.
    args = SimpleNamespace(device="cpu", num_envs=2, gait="cat-smooth", dr_profile="deploy",
                           continue_on_contact=True, limit_n=.5, waypoint_mode="fan",
                           lab_graph=False, physics_wm="timed")
    env = LabEnv(args, 102, 8, False)
    try:
        env.reset()
        sim, legs = env.sim, env.legs
        initial = env.ctx.get_physics_step_count()
        env.step(torch.zeros(2, 12))
        sim.graph = sim._solve
        monkeypatch.setattr(wp, "capture_launch", lambda fn: fn())
        monkeypatch.setattr(sim, "capture", lambda fn: fn)
        env.reset_lanes.enabled = True
        for i in range(3):
            env.episode_length_buf[i % 2] = env.max_episode_length - 1
            other = 1 - i % 2
            legs.feedback.cmd_ticks[other] = 5
            old = legs.feedback.previous_target[other].clone()
            env.step(torch.full((2, 12), .01 * (i + 1)))
            torch.testing.assert_close(sim.data.ctrl[other], old)
            assert env.episode_length_buf[i % 2] == 0
            assert env.episode_length_buf[other] > 0
        assert env.ctx.get_physics_step_count() - initial == sim.ticks == 20
        assert sim.replays == 15 and env.reset_lanes.replays == 2
    finally:
        env.close()
