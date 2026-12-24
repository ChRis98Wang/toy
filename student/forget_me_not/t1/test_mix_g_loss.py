"""Adaptive distillation keeps contact and tracking measurements offline."""
import unittest

import torch

from . import test_distill_d_replay as replay_d
from .distill_fk import command_feet, foot_loss, trajectory_weights
from .distill_loss import update_student
from .distill_policy import JointStudent
from .distill_ppo import PPOConfig, sample_action
from .future_risk import WEIGHT
from .train import make_optimizer


class AdaptiveLossTest(unittest.TestCase):
    def data(self, forecast=True):
        run = replay_d.FootMemoryReplayTest()
        run.setUp()
        model = run.model = JointStudent(sync_read=True, foot_memory=True, future_risk=forecast).eval()
        with torch.no_grad():
            model.actor.odo_head.bias[0] = 2.
        action = run.collect()
        batch = run.batch
        done = batch["done"]  # lane 1 ends at tick 2
        valid = torch.ones_like(done)
        valid[4, 2] = False
        teacher = model.home + torch.randn_like(action) * .04
        teacher[~valid] = float("nan")
        takeover = torch.zeros_like(done)
        takeover[4:6, 0] = True  # censor every complete horizon on this lane
        takeover[:, 2] = True
        swing = torch.zeros(*done.shape, 4, dtype=torch.bool)
        swing[2, :, 0] = True  # two valid edges and a reset
        swing[3, [0, 2], 1] = True  # controller change or invalid end
        swing[3, 1, 3] = swing[4, 1, 2] = True
        zero = torch.zeros_like(done, dtype=torch.float32)
        peak = torch.zeros_like(swing, dtype=torch.float32)
        peak[takeover] = 500.
        peak[2, 1, 3] = 80.
        peak[5, 1, 2] = 70.
        batch.update(adaptive_distill=torch.ones_like(done), measured_q=teacher.clone(),
                     valid=valid, teacher=teacher, swing=swing, takeover=takeover,
                     motion=torch.zeros(*done.shape, 3), leg_toy_peak_n=peak,
                     toy_events=zero, toy_contact_s=zero, episode_peak_toy_force_n=zero)
        return model, batch, action

    def test_real_replay_censors_impact_labels_and_normalizes_before_splitting(self):
        model, batch, _ = self.data()
        opt = make_optimizer(model, 0.)
        for key in ("teacher", "measured_q", "leg_toy_peak_n"):
            batch[key].requires_grad_()
        first = None
        for chunk in (3, 1):
            stats = update_student(model, opt, model.initial(3), batch, batch_envs=chunk,
                                   precision_distill=True, swing_weight=2., delta_weight=.3)
            self.assertEqual(stats["valid_samples"], 26)
            self.assertEqual(stats["future_risk_samples"], 4 * 4)
            self.assertEqual(stats["future_hard_rate_FL"], 0.)
            self.assertAlmostEqual(stats["future_hard_rate_RR"], .75)
            self.assertAlmostEqual(stats["future_hard_rate_RL"], .25)
            self.assertEqual(stats["fk_touchdown_count"], 4)
            self.assertEqual(stats["fk_measured_count"], 3)
            self.assertAlmostEqual(stats["fk_measured_xy_error_cm"], 0., places=5)
            self.assertEqual(stats["prehard_steps"], 4)
            self.assertEqual(stats["delta_pairs"], 19)
            for key in ("fk_swing_xyz_error_cm", "fk_touchdown_xy_error_cm", "fk_touchdown_vz_mae_mps"):
                self.assertGreater(stats[key], 0.)
            for key in ("teacher", "measured_q", "leg_toy_peak_n"):
                self.assertIsNone(batch[key].grad)
            self.assertAlmostEqual(stats["loss"], stats["joint_loss"] + stats["odometer_loss"] +
                                   stats["fk_loss"] + stats["fk_swing_loss"] + stats["fk_touchdown_loss"] +
                                   .3 * stats["delta_loss"] + WEIGHT * stats["future_risk_loss"], places=5)
            grad = model.future_risk.predict[-1].weight.grad
            self.assertGreater(grad.abs().max(), 0.)
            if first is None:
                first = stats, grad.clone()
            else:
                self.assertAlmostEqual(first[0]["loss"], stats["loss"], places=5)
                torch.testing.assert_close(first[1], grad, rtol=2.e-4, atol=1.e-7)

    def test_measured_miss_prioritizes_student_and_gradients_reach_both_targets(self):
        valid = torch.ones(2, 3, dtype=torch.bool)
        swing = torch.zeros(2, 3, 4, dtype=torch.bool)
        swing[0, :, 0] = True
        takeover = torch.zeros_like(valid)
        takeover[:, 2] = True
        target = torch.zeros(2, 3, 12)
        measured = target.clone()
        measured[1, [0, 2], 1] = .7
        batch = dict(valid=valid, adaptive_distill=valid, takeover=takeover, teacher=target,
                     measured_q=measured, swing=swing)
        weights = trajectory_weights(batch, valid[:1], 6)
        edge = weights["fk_edge_weight"]
        torch.testing.assert_close(edge[0, :, 0], torch.tensor([3., 1.5, 1.5]))
        self.assertEqual(edge.sum(), 6.)
        command = target.clone()
        command[1, 0, 2] = .4
        command.requires_grad_()
        trajectory = (weights["fk_swing_weight"], edge, weights["fk_measured_miss"])
        loss, metrics = foot_loss(command, target, valid, swing, None, trajectory=trajectory,
                                  reference=weights["fk_reference"])
        loss.backward()
        self.assertTrue((command.grad[:, 0, :3].abs().sum(-1) > 0.).all())
        self.assertFalse(command.grad[:, 1:].any())
        expected = (command_feet(command) - command_feet(target))[1, 0, 0, 2].abs() / .02
        torch.testing.assert_close(metrics["fk_touchdown_vz_sum_mps"], expected)

    def test_ppo_keeps_trajectory_without_precision_and_counts_autonomous_samples(self):
        model, batch, action = self.data()
        ppo = PPOConfig(epochs=1, target_kl=0.)
        sampled, logp = sample_action(action, ppo.std, None)
        batch.update(action=sampled, logp=logp, reward=torch.zeros_like(logp), bootstrap=torch.zeros(3))
        stats = update_student(model, make_optimizer(model, 0.), model.initial(3), batch, ppo=ppo)
        self.assertEqual(stats["ppo_samples"], 16)
        self.assertEqual(stats["future_risk_samples"], 16)
        self.assertNotIn("fk_loss", stats)
        self.assertGreater(stats["fk_touchdown_loss"], 0.)

    def test_no_student_forecasts_or_edges(self):
        model, batch, _ = self.data()
        batch["takeover"].fill_(True)
        batch["swing"].zero_()
        optimizer = make_optimizer(model, 1.e-4)
        stats = update_student(model, optimizer, model.initial(3), batch, precision_distill=True)
        self.assertEqual(stats["future_risk_samples"], 0)
        for param in model.future_risk.predict.parameters():
            self.assertIsNone(param.grad)
            self.assertNotIn(param, optimizer.state)
        self.assertIn(model.future_risk.correct[-1].weight, optimizer.state)
        self.assertNotIn("future_hard_rate", stats)
        self.assertEqual(stats["fk_touchdown_count"], 0)
        self.assertEqual(stats["fk_touchdown_loss"], 0.)
        self.assertNotIn("fk_touchdown_vz_mae_mps", stats)
        self.assertEqual(stats["prehard_steps"], 0)

    def test_other_students_can_enable_tracking_without_forecast_module(self):
        model, batch, _ = self.data(False)
        del batch["leg_toy_peak_n"]
        stats = update_student(model, make_optimizer(model, 0.), model.initial(3), batch)
        self.assertGreater(stats["fk_swing_loss"], 0.)
        self.assertNotIn("future_risk_samples", stats)
