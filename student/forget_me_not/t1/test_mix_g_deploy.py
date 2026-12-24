"""Adaptive distillation. Closed-loop replay of the robot API without Lab or a teacher."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import distill, gait, lab_tof, locked_plan, test_distill_d_replay, train
from .distill_policy import ADAPTIVE_VERSION, FORMAT, JointController, JointStudent, student_observation
from .foot_memory import VERSION as FOOT_VERSION
from .future_risk import VERSION as RISK_VERSION
from .packed import packed_replay
from .test_footprint_tof import _scene


def _payload(model, variant):
    config = dict(gait="trot-precision", mixed_variant=variant, sync_read=True,
                  foot_memory=FOOT_VERSION, future_risk=RISK_VERSION,
                  adaptive_distill=ADAPTIVE_VERSION, dagger_mse=False,
                  plan_action=variant in ("B", "E"),
                  plan_lock=locked_plan.VERSION if variant == "E" else None)
    return dict(format=FORMAT, student=model.state_dict(), profile=model.profile,
                frequency=3.2, config=config)


class SensorOnlyDeployment(unittest.TestCase):
    @torch.no_grad()
    def test_upgrading_legacy_students_preserves_issued_commands(self):
        torch.manual_seed(194)
        depth, gravity, _ = _scene(block=(.84, .16, .05))
        command = torch.tensor([[.8, .2, .6, .8, 16.]])
        for variant in ("A", "B", "C", "D", "E", "F"):
            with self.subTest(variant=variant):
                old = JointStudent(sync_read=True, foot_memory=variant in ("D", "F"),
                                   future_risk=variant == "F", locked_plan=variant == "E",
                                   plan_frequency=3.2 if variant in ("B", "E") else None).eval()
                # Exercise all learned correction paths that already existed.
                if old.plan_action is not None:
                    old.plan_action.mapper[-1].bias.fill_(.5)
                if old.foot_memory is not None:
                    old.foot_memory.mapper[-1].weight.normal_(0., .1)
                if old.future_risk is not None:
                    old.future_risk.correct[-1].weight.normal_(0., .1)
                ck = dict(config=dict(gait="trot-precision"), profile=old.profile, frequency=3.2)
                new = distill._upgrade_student(old, ck, variant)
                loaded = JointStudent.from_payload(_payload(new, variant)).eval()
                original, adapted = old.initial(1), loaded.initial(1)
                prev = old.home[None]
                for tick in range(3):
                    proprio = student_observation(torch.zeros(1, 3), gravity[None], prev,
                                                   torch.zeros_like(prev), prev, torch.tensor([.064 * tick]))
                    obs = dict(proprio=proprio, command=command, depth=depth[None],
                               fresh=torch.tensor([tick == 0]), depth_age_s=torch.tensor([gait.DT * tick]))
                    mean, original, _ = old.act(**obs, state=original)
                    updated, adapted, _ = loaded.act(**obs, state=adapted)
                    prev = old.decode(mean)
                    torch.testing.assert_close(loaded.decode(updated), prev, rtol=0., atol=0.)

    @torch.no_grad()
    def test_paper_checkpoint_matches_collection_with_held_and_delayed_tof(self):
        torch.manual_seed(22408)
        model = JointStudent("paper", sync_read=True, foot_memory=True, future_risk=True,
                             adaptive_distill=True, plan_frequency=3.2, locked_plan=True).eval()
        # Exercise both action corrections even with a synthetic checkpoint.
        model.foot_memory.mapper[-1].weight.normal_(0., .1)
        model.future_risk.correct[-1].weight.normal_(0., .1)
        model.plan_action.mapper[-1].bias.fill_(.5)
        model.actor.odo_head.bias[0] = 2.
        with TemporaryDirectory() as root:
            path = Path(root) / "student.pt"
            torch.save(_payload(model, "E"), path)
            robot = JointController.from_checkpoint(path)

        state = model.initial(1)
        prev = q = model.home[None]
        vel = torch.zeros_like(q)
        phase = torch.zeros(1)
        gyro = torch.tensor([[.1, -.1, .03]])
        for tick in range(17):
            now = 1. + tick * gait.DT
            command = torch.tensor([[1. - tick * .01, .1, .6, .8, 18. - tick * gait.DT]])
            fresh = tick % 5 == 0
            if fresh:
                raw, gravity, _ = _scene(block=(.84, .16 if tick < 10 else -.16, .05), raw=True)
                stamp = now - (.055 if tick else 0.)
                image = lab_tof.reduce_depth(raw[None])
            # Repeat a timestamp once at each hold. It must never create a new token.
            send = fresh or tick % 5 == 1
            angles = robot.step(time_s=now, omega=gyro[0], gravity=gravity, q=q[0], qd=vel[0],
                                command=command[0], depth_m=raw if send else None,
                                depth_time_s=stamp if send else None)
            # Labels carried by a rollout must never influence the sampled action.
            obs = dict(proprio=student_observation(gyro, gravity[None], q, vel, prev, phase),
                       command=command, depth=image, fresh=torch.tensor([fresh]),
                       depth_age_s=torch.tensor([now - stamp]), teacher=torch.randn_like(q),
                       terrain_target=torch.full((1, 324), torch.nan),
                       leg_toy_peak_n=torch.full((1, 4), torch.nan))
            mean, state, _ = model.sample_inplace(obs, state, obs["fresh"].nonzero().flatten())
            prev = model.decode(mean)
            torch.testing.assert_close(torch.from_numpy(angles), prev[0], rtol=1.e-4, atol=5.e-6)
            torch.testing.assert_close(robot.memory, state, rtol=1.e-4, atol=5.e-6)
            torch.testing.assert_close(torch.from_numpy(robot.risk_probabilities()),
                                       model.risk_probabilities(state)[0], rtol=1.e-4, atol=5.e-6)
            # Feed a lagged encoder measurement back to both paths.
            vel = .25 * (prev - q) / gait.DT
            q = q + gait.DT * vel
            phase = (phase + gait.DT * 3.2) % 1.
        self.assertTrue((model.foothold_points(state)[..., 2] < 0.).any())
        robot.reset()
        self.assertIsNone(robot.risk_probabilities())
        torch.testing.assert_close(robot.memory, model.initial(1))
        torch.testing.assert_close(robot.previous_q_command, model.home[None])

    def test_bad_sensor_packets_do_not_advance_controller(self):
        model = JointStudent(sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True)
        robot = JointController(model, frequency=3.2, timeout_s=.18)
        packet = dict(omega=np.zeros(3), gravity=[0., 0., -1.], q=gait.HOME, qd=np.zeros(12),
                      command=[1., .1, 0., 1., 12.])
        frame = _scene()[0]
        with self.assertRaises(ValueError):
            robot.step(time_s=0., **packet)
        robot.step(time_s=0., depth_m=frame, depth_time_s=0., **packet)
        before = robot.memory.clone()
        for bad in (dict(gravity=[0., 0., 0.]), dict(omega=[0., np.nan, 0.]),
                    dict(qd=np.full(12, np.inf)), dict(q=np.zeros(14)), dict(q=np.full(12, 1.e100)),
                    dict(command=[.5, 0., 0., 0., 1.]), dict(command=[6., 0., 0., 1., 1.]),
                    dict(depth_m=frame), dict(depth_m=frame, depth_time_s=.03),
                    dict(depth_m=np.zeros((190, 288)), depth_time_s=.01)):
            with self.subTest(fields=list(bad)), self.assertRaises(ValueError):
                robot.step(time_s=gait.DT, **(packet | bad))
            self.assertEqual(robot.time_s, 0.)
            torch.testing.assert_close(robot.memory, before, rtol=0., atol=0.)
        # Clamping by itself would hide an infinite command at the joint limit.
        bad_action = (torch.full((1, 12), torch.inf), model.initial(1), {})
        with patch.object(model, "act", return_value=bad_action), self.assertRaises(FloatingPointError):
            robot.step(time_s=gait.DT, **packet)
        self.assertEqual(robot.time_s, 0.)
        torch.testing.assert_close(robot.memory, before, rtol=0., atol=0.)
        for tick in range(1, 10):
            robot.step(time_s=tick * gait.DT, **packet)
        with self.assertRaises(TimeoutError):
            robot.step(time_s=.20, depth_m=frame, depth_time_s=0., **packet)

    def test_adaptive_payload_and_async_replay_mid_swing(self):
        for variant in ("A", "B", "C", "D", "E", "F"):
            with self.subTest(variant=variant):
                data = test_distill_d_replay.FootMemoryReplayTest()
                data.setUp()
                plan = variant in ("B", "E")
                model = data.model = JointStudent(
                    sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True,
                    plan_frequency=3.2 if plan else None, locked_plan=variant == "E").eval()
                with torch.no_grad():
                    model.actor.odo_head.bias[0] = 2.
                    model.foot_memory.mapper[-1].weight.normal_(0., .1)
                    model.future_risk.correct[-1].weight.normal_(0., .1)
                    if plan:
                        model.plan_action.mapper[-1].weight.normal_(0., .1)
                ck = _payload(model, variant)
                loaded = JointStudent.from_payload(ck).eval()
                self.assertEqual(loaded.plan_action is not None, plan)
                for mismatch in (dict(adaptive_distill="other"), dict(dagger_mse=True),
                                 dict(sync_read=False), dict(plan_action=not plan)):
                    with self.assertRaises(ValueError):
                        JointStudent.from_payload(dict(ck, config=dict(ck["config"], **mismatch)))
                if not plan:
                    continue
                expected = data.collect()
                source = data.batch
                initial = loaded.initial(3)
                for i in range(2):
                    obs = {k: source[k][i] for k in ("proprio", "command", "depth", "fresh", "depth_age_s")}
                    loaded.sample_inplace(obs, initial, obs["fresh"].nonzero().flatten())
                if variant == "E":
                    end = loaded.foot_memory.state_size
                    lock = initial[:, -end - 12:-end].reshape(3, 4, 3)
                    self.assertTrue(lock[..., 2].eq(1.).any())
                batch = {k: v[2:] for k, v in source.items()}
                batch["foothold_delta"] = torch.full((7, 3, 4, 2), torch.nan, requires_grad=True)
                packed = packed_replay(loaded, initial, batch)
                online = train.replay(loaded, initial, batch)
                for out in (packed, online):
                    torch.testing.assert_close(out["mean"], expected[2:], atol=5e-6, rtol=1e-4)
                weights = [loaded.plan_action.mapper[-1].weight, loaded.foot_memory.mapper[-1].weight,
                           loaded.future_risk.correct[-1].weight, batch["foothold_delta"]]
                grads = torch.autograd.grad(packed["mean"].sum(), weights, allow_unused=True)
                self.assertIsNone(grads[-1])
                for grad in grads[:-1]:
                    self.assertGreater(grad.abs().max().item(), 0.)
