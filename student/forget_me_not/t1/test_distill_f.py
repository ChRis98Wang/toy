"""Sensor boundary, time alignment, control and checkpoint contract for F."""
import contextlib
import io
import unittest

import torch

from . import distill, train, test_distill_d_replay as replay_d
from .distill_loss import update_student
from .distill_policy import FORMAT, JointStudent
from .foot_memory import VERSION as FOOT_VERSION
from .future_risk import (FutureRisk, HORIZON, MAX_CORRECTION_RAD, VERSION,
                          WEIGHT, forecast_report, future_labels, probabilities, risk_sums)
from .packed import packed_replay


class Forecast(unittest.TestCase):
    def test_endpoints_and_incomplete_labels(self):
        peaks = torch.zeros(10, 3, 4)
        peaks[5, 0] = torch.tensor([.5, .51, 60., 60.01])
        peaks[6, 0, 0] = 99.
        peaks[2, 1, 1] = 65.
        peaks[3, 1] = 90.  # first tick AFTER reset
        done = torch.zeros(10, 3, dtype=torch.bool)
        done[2, 1] = done[-1, 1] = True
        valid = torch.ones_like(done)
        valid[3, 2] = False
        peaks[3, 2, 0] = float("nan")
        y, mask = future_labels(peaks, valid, done)
        self.assertEqual(y[0, 0].tolist(), [[False, False], [True, False], [True, False], [True, True]])
        self.assertTrue(y[1, 0, 0, 1])
        self.assertEqual(mask.sum(0).tolist(), [5, 10, 1])
        self.assertEqual(y[0, 1, :, 0].tolist(), [False, True, False, False])
        self.assertTrue(y[2, 1, 1, 1])
        self.assertTrue(y[3, 1].all())
        self.assertTrue(mask[4, 2])
        self.assertFalse(mask[5, 0])
        self.assertFalse(future_labels(peaks[:1], valid[:1], done[:1])[1].any())

    def test_report_excludes_repeat_contact_and_second_episode(self):
        done = torch.zeros(9, 1, dtype=torch.bool)
        done[6] = True
        pending = torch.ones_like(done)
        pending[7:] = False
        peak = torch.zeros(9, 1, 4)
        peak[4:6, 0, 0] = 90.
        peak[7:] = 500.
        prob = torch.zeros(9, 1, 4, 2)
        prob[:6, 0, 0] = 1.
        report = forecast_report(prob, peak, pending, done, torch.zeros_like(done))
        self.assertEqual(report["all"]["leg_windows"], 28)
        self.assertEqual(report["previously_clear"]["leg_windows"], 22)
        self.assertEqual(report["previously_clear"]["hard"]["brier"], 0.)
        self.assertEqual(report["previously_clear"]["hard"]["bins"][-1]["count"], 4)
        self.assertEqual(report["all"]["contact"]["actual"], 6 / 28)

    def test_gradients_and_gates(self):
        head = FutureRisk(16)
        memory = torch.randn(2, 3, 16, requires_grad=True)
        args = [memory, torch.randn(2, 3, 49), torch.randn(2, 3, 128), torch.randn(2, 3, 12)]
        logits, delta = head(*args)
        self.assertFalse(delta.any())
        with torch.no_grad():
            head.correct[-1].bias.fill_(2.)
        logits, delta = head(*args)
        prob = probabilities(logits)
        self.assertTrue((prob[..., 1] <= prob[..., 0]).all())
        self.assertTrue((delta.abs() <= MAX_CORRECTION_RAD).all())
        delta.square().sum().backward()
        self.assertGreater(head.correct[-1].weight.grad.abs().sum(), 0.)
        self.assertIsNone(head.predict[-1].weight.grad)
        labels = torch.zeros_like(logits, dtype=torch.bool)
        labels[1, 0, 0] = True
        valid = torch.ones(2, 3, dtype=torch.bool)
        valid[0, 1] = False
        logits = torch.zeros_like(logits, requires_grad=True)
        loss, values = risk_sums(logits, labels, valid, 1.)
        self.assertAlmostEqual(values["future_hard_rate_FL"].item(), 1.)
        self.assertAlmostEqual(values["future_contact_pred"].item(), 2.5)
        self.assertAlmostEqual(values["future_hard_pred"].item(), 1.25)
        loss.backward()
        self.assertFalse(logits.grad[0, 1].any())
        self.assertEqual(logits.grad[..., 1].count_nonzero().item(), 1)

    def test_runtime_matches_training_and_deployment(self):
        data = replay_d.FootMemoryReplayTest()
        data.setUp()
        model = data.model = JointStudent(sync_read=True, foot_memory=True, future_risk=True).eval()
        with torch.no_grad():
            model.actor.odo_head.bias[0] = 2.
            model.future_risk.correct[-1].weight.normal_(0., .2)
        action = data.collect()
        batch = data.batch
        peaks = torch.zeros(9, 3, 4)
        peaks[2, 1, 3] = 80.
        batch.update(leg_toy_peak_n=peaks, teacher=model.home + .04 * torch.randn_like(action),
                     valid=torch.ones_like(batch["done"]), takeover=torch.zeros_like(batch["done"]),
                     motion=torch.zeros(9, 3, 3))
        with torch.no_grad():
            packed = packed_replay(model, model.initial(3), batch)
            online = train.replay(model, model.initial(3), batch)
            torch.testing.assert_close(packed["mean"], action, rtol=1.e-4, atol=5.e-6)
            torch.testing.assert_close(probabilities(packed["future_logits"]), online["future_prob"])
            trace = model.initial(3)
            obs = {k: batch[k][0] for k in ("proprio", "command", "depth", "fresh", "depth_age_s")}
            _, state, aux = model.act(**obs, state=trace)
            torch.testing.assert_close(model.risk_probabilities(state), aux["future_prob"])
            cfg = dict(sync_read=True, gait="trot-precision", mixed_variant="F", foot_memory=FOOT_VERSION,
                       future_risk=VERSION, dagger_mse=True)
            ck = dict(config=cfg, format=FORMAT, profile="small", frequency=3.2, student=model.state_dict())
            with self.assertRaisesRegex(ValueError, "future risk"):
                JointStudent.from_payload(dict(ck, config=dict(cfg, future_risk=None)))
            loaded = JointStudent.from_payload(ck).eval()
            tmp = dict(batch, leg_toy_peak_n=torch.full_like(peaks, float("nan")))
            torch.testing.assert_close(packed_replay(loaded, loaded.initial(3), tmp)["mean"], packed["mean"])
            loaded.future_risk.enabled = False
            ablated = packed_replay(loaded, loaded.initial(3), tmp)
            self.assertFalse(ablated["risk_delta"].any())
            torch.testing.assert_close(ablated["future_logits"], packed["future_logits"])
            self.assertGreater((ablated["mean"] - packed["mean"]).abs().max(), 0.)
        opt = train.make_optimizer(model, 1.e-3)
        stats = update_student(model, opt, model.initial(3), batch, batch_envs=2, dagger_mse=True)
        self.assertEqual(stats["future_risk_samples"], 4 * 12)
        self.assertAlmostEqual(stats["future_hard_rate_RR"], 3 / 12)
        self.assertAlmostEqual(stats["future_contact_rate"], 3 / 48)
        self.assertAlmostEqual(stats["loss"], stats["joint_loss"] + stats["odometer_loss"]
                               + WEIGHT * stats["future_risk_loss"], places=5)
        self.assertGreater(model.future_risk.predict[-1].weight.grad.abs().max(), 0.)
        self.assertGreater(model.future_risk.correct[-1].weight.grad.abs().max(), 0.)
        self.assertGreater(stats["risk_correction_abs_rad"], 0.)

    def test_cli(self):
        cli = ["--toy-root", ".", "--fresh-mix", "--legacy-mix", "--variant", "F", "--fast-distill", "--teacher", "teacher.pt",
               "--teacher-iteration", "22408", "--teacher-toys", "80", "--num-envs", "2048",
               "--steps", "128", "--batch-envs", "64", "--seed", "31517", "--until", "50000"]
        args = distill.options(cli)
        self.assertEqual(args.variant, "F")
        self.assertTrue(args.fused_tof and args.teacher_graph and args.progressive_dr)
        spec = distill._mixed_resume(args, {}, {}, None)
        self.assertTrue(spec["student_only"])
        self.assertEqual(HORIZON, 6)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            distill.options(cli + ["--ablate-risk"])
        args = distill.options(["--toy-root", ".", "--eval-student", "student.pt", "--toys", "64",
                                "--layouts", "10", "--num-envs", "128", "--eval-full-dr", "--ablate-risk"])
        self.assertTrue(args.ablate_risk)
