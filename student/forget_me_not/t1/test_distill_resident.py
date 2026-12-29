"""Cross-layout regression with Lab and a local T1 asset, no teacher weights required."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(not (Path(__file__).resolve().parents[3] / "assets/t1.xml").exists(),
                    reason="private T1 asset required for integration")
@pytest.mark.parametrize("front_square", [False, True])
def test_resident_mixed_training(front_square):
    pytest.importorskip("isaaclab")
    import warp as wp
    from t1.gait import gait_settings
    from t1.task import Task
    from t1.foothold_safety import footprint_safe
    from .distill_env import scene
    from .distill_policy import JointStudent
    from .distill_rollout import Stream

    wp.init()
    teacher = SimpleNamespace(settings=gait_settings("trot-precision"), adaptive_speed=True,
                              toy_shapes="rich", bind=lambda legs: None)
    args = SimpleNamespace(front_square=front_square, num_envs=2, lab_graph=False, progressive_dr=True, progressive_timeout=True,
                           out=None, device="cpu", eval=False, eval_teacher=False, vision_dr="v25",
                           contact_cone="elliptic", terrain_weight=.02, risk_weight=.05)
    env = None
    with wp.ScopedDevice("cpu"):
        try:
            for i, (count, duration) in enumerate(((80, 18), (4, 22), (32, 20), (80, 18))):
                seed = 31517 + i
                args.mixed_layout = SimpleNamespace(toys=count, full=.25, heavy=.3)
                env = scene(args, seed, count, teacher, resident=env)
                legs = env.legs
                task = legs.task
                fixed = (id(env.ctx), id(env.sim), id(env.reset_lanes), id(legs), id(legs.fast_contacts),
                         legs.toy_indices.data_ptr(), task.hm.h.data_ptr(), task.hm.support.data_ptr(),
                         task.landing_clearance.field.h.data_ptr(), task.toy_field.h.data_ptr())
                if not i:
                    pointers = fixed
                    sampler = Stream(env, teacher, JointStudent(sync_read=True), seed, args.vision_dr,
                                     heavy_probability=.3, fast_distill=True)
                    storage = sampler.state.data_ptr()
                else:
                    sampler.start_layout(seed, .3)
                    assert sampler.state.data_ptr() == storage and not sampler.state.any()
                    assert sampler.reset.all() and not sampler.takeover.any()
                    assert pointers == fixed
                assert env.max_episode_length == duration * 50
                assert env.sim.ticks == i * 5
                assert not legs.episodes.events.any() and not env.episode_length_buf.any()
                assert (sampler.camera.ticks == -1).all()
                assert sampler.camera.visual.episodes.light_probability == .7
                ids = legs.toy_indices
                assert sorted(ids[ids >= 0].tolist()) == list(range(count))
                expected = Task("cpu", **legs.settings, dr_profile="deploy", waypoint_mode="fan",
                                toy_shapes="rich", adaptive_speed=True, finish_lead_m=.15, fan_fov_deg=112,
                                front_square=front_square)
                assert task.toys == expected.toys
                for a, b in ((task.hm.h, expected.hm.h), (task.hm.support, expected.hm.support),
                             (task.hm.toy_margin, expected.hm.toy_margin),
                             (task.toy_field.h, expected.toy_field.h),
                             (task.landing_clearance.field.h, expected.landing_clearance.field.h)):
                    torch.testing.assert_close(a, b)
                # Force exact tests at every new toy and nearby candidate points.
                xy = torch.tensor([[t.x, t.y] for t in task.toys])
                order = torch.argsort(ids)[-count:]
                xyz = torch.as_tensor(env.sim.mj_model.geom_pos, dtype=torch.float32)[order]
                torch.testing.assert_close(xyz[:, :2], xy)
                torch.testing.assert_close(legs.dynamics.toy_xyz[order - 1], xyz)
                candidates = xy[None, None, :, :].expand(1, 4, -1, 2)
                rot = torch.eye(3)[None]
                for offset in (0., .05, .10):
                    assert torch.equal(footprint_safe(task, candidates + offset, rot),
                                       footprint_safe(expected, candidates + offset, rot))
                if i == 1:
                    assert env.reuse_planner
                env.begin_rollout(i + 1)
                env.step(legs.feedback.home.repeat(2, 1))
                sampler.state.fill_(1)
                sampler.takeover.fill_(True)
                legs.episodes.events.fill_(9)
        finally:
            if env is not None:
                env.close()
