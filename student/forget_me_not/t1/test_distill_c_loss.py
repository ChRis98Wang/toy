"""Check student-only action regression through the actual FMN replay."""
import unittest

import torch

from .distill_loss import update_student
from .distill_policy import JointStudent
from .packed import packed_replay
from .train import make_optimizer


class DaggerLossTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(105)
        self.model = JointStudent(sync_read=True).eval()
        self.initial = self.model.initial(3)
        # Keep weights fixed between replay comparisons, preserving the
        # separate clipping groups used by the training optimizer.
        self.optimizer = make_optimizer(self.model, 0.)
        fresh = torch.zeros(5, 3, dtype=torch.bool)
        fresh[0] = True
        fresh[3, 1] = True
        done = torch.zeros_like(fresh)
        done[2, 1] = True
        valid = torch.ones_like(fresh)
        valid[:, 2] = False
        valid[2:, 0] = False
        self.batch = dict(
            proprio=torch.randn(5, 3, 44), command=torch.randn(5, 3, 5),
            depth=torch.rand(5, 3, 42, 72) + .5, depth_age_s=torch.rand(5, 3) * .07,
            choice=torch.zeros(5, 3, self.model.actor.long_term_length, dtype=torch.bool),
            fresh=fresh, done=done, valid=valid, takeover=~valid,
            swing=torch.rand(5, 3, 4) > .5, motion=torch.randn(5, 3, 3) * .01,
            teacher=self.model.home + torch.randn(5, 3, 12) * .08,
        )
        self.batch["teacher"][~valid] = float("nan")

    def update(self, chunk=3, **kwargs):
        return update_student(self.model, self.optimizer, self.initial, self.batch, chunk,
                              dagger_mse=True, **kwargs)

    def test_unclamped_mse_and_gradients_ignore_auxiliary_labels_and_chunk_size(self):
        # The command clamp changes reported tracking errors only.
        self.model.hi[0] = self.model.home[0] - .2
        out = packed_replay(self.model, self.initial, self.batch)
        valid = self.batch["valid"]
        target = self.batch["teacher"][valid]
        mse = (self.model.decode(out["mean"][valid], clamp=False) - target).square().mean()
        mse.backward()
        self.assertTrue(all(p.grad is None for n, p in self.model.named_parameters()
                            if n.startswith("actor.odo_")))
        reference = {n: p.grad.clone() for n, p in self.model.named_parameters() if p.grad is not None}
        self.assertGreater(reference["actor.module.0.weight"].abs().max().item(), 0.)

        for chunk in (3, 1):
            # Distinct odometer labels should affect the side GRU alone.
            self.batch["motion"].mul_(-2.)
            stats = self.update(chunk)
            self.assertEqual(stats["valid_samples"], 7)
            self.assertEqual(stats["student_updates"], 1)
            self.assertAlmostEqual(stats["joint_loss"], mse.item(), places=6)
            self.assertNotAlmostEqual(stats["joint_rmse_rad"] ** 2, mse.item())
            self.assertGreater(stats["odometer_loss"], 0.)
            self.assertGreater(self.model.actor.odo_head.weight.grad.abs().max().item(), 0.)
            for name, gradient in reference.items():
                torch.testing.assert_close(self.model.get_parameter(name).grad, gradient,
                                           rtol=1.e-4, atol=1.e-7)

    def test_reject_takeovers_and_other_objectives(self):
        for args in (dict(swing_weight=2.), dict(delta_weight=.1), dict(precision_distill=True),
                     dict(ppo=object()), dict(heads=object())):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "uniform action MSE"):
                self.update(**args)
        self.batch["takeover"][0, 0] = True
        with self.assertRaisesRegex(ValueError, "teacher-controlled"):
            self.update()
        del self.batch["takeover"]
        with self.assertRaisesRegex(ValueError, "takeover mask"):
            self.update()
