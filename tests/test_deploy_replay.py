"""Exercise the same paired reset, decision and step as a deploy evaluation."""

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv

from qyro_t1.registry import env_cfg
from t1.learner import Learner
from tools.overlay import draw_waypoint, waypoint_status
from tools.probes import PlaySimulator, PlayTask, predict
from tools.sim_play import options


def test_deploy_fan_replay_matches_paired_evaluation():
    args = options(["--dr-profile", "deploy", "--waypoint-mode", "fan"])
    settings = dict(seed=102, toys=16, dr_profile=args.dr_profile, waypoint_mode=args.waypoint_mode)
    cfg = env_cfg(play=True, limit_n=.5, **settings)
    cfg.scene.num_envs = 2
    cfg.episode_length_s = .8
    cfg.actions["legs"].mixed_start = False
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        legs = env.action_manager.get_term("legs")
        task = PlayTask("cpu", **settings)
        replay = PlaySimulator(
            task, .5, limit_n=.5, dynamics_seed=102, fan_seed=102, dr_profile="deploy", steps=40,
        )
        assert replay.task.toys == legs.task.toys and task.half_width == 1.10
        legs.phase.fill_(replay.phase.item())
        legs.sync_target()
        for field in ("qpos", "qvel", "route"):
            expected = getattr(replay, field)
            torch.testing.assert_close(getattr(legs, field), expected.expand(2, -1))
        torch.testing.assert_close(legs.dynamics.wheel_params(), replay.dynamics.wheel_params().expand(2, -1))
        torch.testing.assert_close(legs.feedback.previous_target, replay.feedback.previous_target.expand(2, -1))
        assert legs.feedback.cmd_ticks.tolist() == replay.feedback.cmd_ticks.tolist() * 2

        torch.manual_seed(11)
        agent = Learner(task, "cpu", 32)
        # Cover the first delayed command and the first historical observation.
        assert replay.feedback.cmd_ticks.item() > 0 and replay.feedback.obs_ticks.item() == 1
        for _ in range(2):
            expected = legs.task.proprio(
                legs.policy_state(), legs.prev, legs.phase, remaining=legs.remaining, route=legs.route
            )
            action, frame = predict(replay, agent, replay.state())
            np.testing.assert_allclose(frame.obs, expected[0].numpy(), atol=1e-6)
            assert frame.wheel_force is not None and np.isfinite(frame.wheel_force).all()
            env.step(action.expand(2, -1).contiguous())
            row, _ = replay.step(action)
            for a, b in zip(legs.transition["next_s"], row["next_s"]):
                torch.testing.assert_close(a[:1], b, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(legs.transition["route"][:1], row["route"])
            for key in ("dr_prev_target", "dr_delay", "dr_obs_delay", "wheel_params"):
                torch.testing.assert_close(legs.transition[key][:1], row[key])
    finally:
        env.close()


def test_fan_overlay_keeps_command_separate_from_goal():
    scene = mujoco.MjvScene(mujoco.MjModel.from_xml_string("<mujoco/>"), maxgeom=32)
    route = torch.tensor([[.73, .12, .17, 0., 0., 0.]])
    pos = np.array([0., 0., .39])
    status = waypoint_status(pos, route=route, half_width=.96)
    draw_waypoint(
        scene, pos, target=status["target_xy_m"], yaw=status["target_yaw_rad"],
        half_width=status["half_width_m"],
    )
    assert np.isclose(scene.geoms[0].size[1], .96)
    marker = next(g for g in scene.geoms[:scene.ngeom] if g.label == "WP")
    np.testing.assert_allclose(marker.pos[:2], route[0, :2].numpy())
    assert status["center_xy_m"] != status["target_xy_m"] and not status["reached"]
