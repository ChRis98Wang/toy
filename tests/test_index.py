"""Exactness of A1, including boundary cases outside the layout generator."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from t1.spatial import IndexedToyFootprint, ToyFootprint


def toy(kind, x, y, a, b=None):
    return SimpleNamespace(kind=kind, x=x, y=y, a=a, b=a if b is None else b)


class TestSpatialIndex(unittest.TestCase):
    def test_overlap_boundaries_spill_and_nonfinite(self):
        # The first two toys straddle grid divisions after expansion.
        toys = [toy("box", 0.30 + 2.60 / 16, 0.0, 0.09, 0.05),
                toy("cylinder", 0.48, 0.03, 0.08), toy("sphere", 2.905, 0.56, 0.03)]
        idx = IndexedToyFootprint(toys, "cpu")
        self.assertGreater(idx.slots, 1)
        self.assertFalse(idx.overflow)
        g = torch.Generator().manual_seed(101)
        xy = torch.rand((21, 4, 49, 2), generator=g) * torch.tensor([3.5, 1.8]) - torch.tensor([0.1, 0.9])
        boundary = [[float("nan"), 0], [-float("inf"), 0], [0, float("inf")], [2.93, 0.57]]
        for t in toys:
            for off in (-2e-6, 0, 1e-6, 2e-6):
                boundary.extend([[t.x + t.a + off, t.y], [t.x, t.y - t.b - off]])
        xy.reshape(-1, 2)[:len(boundary)] = torch.tensor(boundary)
        ref = ToyFootprint(toys, "cpu")
        self.assertTrue(torch.equal(ref.contains(xy), idx.contains(xy)))
        self.assertTrue(idx.contains(xy).flatten()[:4].all())
        self.assertEqual(idx.fallback_calls, 0)

    def test_overflow_is_exact_and_counted(self):
        toys = [toy("box", 0.38, 0.04, 0.02), toy("sphere", 0.42, 0.065, 0.01)]
        idx = IndexedToyFootprint(toys, "cpu", capacity=1)
        self.assertTrue(idx.overflow)
        # Last point is covered only by the item exceeding capacity.
        xy = torch.tensor([[0.3, 0.02], [0.38, 0.04], [0.42, 0.065]])
        self.assertEqual(idx.contains(xy).tolist(), [False, True, True])
        self.assertEqual(idx.fallback_calls, 1)

    def test_empty(self):
        idx = IndexedToyFootprint([], "cpu")
        xy = torch.tensor([[0.0, 0.0], [1e7, -1e7], [float("nan"), 0.2]])
        self.assertEqual(idx.contains(xy).tolist(), [False, False, True])

    def test_integer_center_keeps_fractional_radius(self):
        idx = IndexedToyFootprint([toy("sphere", 0, 0, 0.04)], "cpu")
        xy = torch.tensor([[0.039, 0.0], [0.041, 0.0]])
        self.assertEqual(idx.contains(xy).tolist(), [True, False])


class TestTaskGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from t1.task import Task
        cls.task_cls = Task

    def test_footprint_and_chosen_index(self):
        from t1.eth.rotations import so3_exp
        g = torch.Generator().manual_seed(101)
        p = torch.rand(48, 3, generator=g) * torch.tensor([3.2, 1.3, 0.0]) + torch.tensor([0, -0.65, 0.38])
        R = so3_exp(torch.randn(48, 3, generator=g))
        for count, dr in [(0, "off"), (16, "pilot"), (96, "off"), (128, "holdout")]:
            with self.subTest(count=count, dr=dr):
                task = self.task_cls(seed=101, toys=count, dr_profile=dr)
                ref = task.safe_target(p, R, return_index=True)
                task.set_variant("A1")
                got = task.safe_target(p, R, return_index=True)
                for a, b in zip(got, ref):
                    torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)

    def test_locked_preview_never_replans_active_legs(self):
        task = self.task_cls(seed=101, toys=16, variant="B")
        p = torch.zeros(2, 3, 3)
        p[..., 0] = torch.arange(3) * 0.6
        R = torch.eye(3).expand(2, 3, 3, 3)
        expected, mask = task.preview(p, R)
        goal = torch.full_like(expected, 0.123)
        valid = torch.tensor([True, False, False, True]).expand(2, 3, 4)
        with patch.object(task, "_choose", wraps=task._choose) as choose:
            xy, ok = task.preview(p, R, locked=(goal, valid))
            self.assertEqual(choose.call_count, 1)
            self.assertEqual(choose.call_args.args[0].shape, (12, 49, 2))
        self.assertTrue(torch.equal(ok, valid | mask))
        self.assertTrue(torch.equal(xy[valid], goal[valid]))
        torch.testing.assert_close(xy[~valid], expected[~valid], rtol=0, atol=0, equal_nan=True)
        with patch.object(task, "_choose", side_effect=AssertionError("replanned locked leg")):
            task.preview(p, R, locked=(goal, torch.ones_like(valid)))

    def test_cached_feet_retain_grad_and_reward_uses_lock(self):
        task = self.task_cls(seed=101, toys=0, variant="A1")
        p = torch.tensor([[0.0, 0.0, 0.38]], requires_grad=True)
        R = torch.eye(3)[None]
        v = torch.zeros(1, 3)
        q = task.home[None].clone().requires_grad_(True)
        state = (p, R, v, v, q, torch.zeros_like(q))
        action = torch.zeros(1, 12)
        # At least one diagonal group is at its scheduled touchdown.
        phase = torch.tensor([0.45 + (0.03 - 0.02) * task.gait.hz])
        args = (state, state, action, action, phase, torch.zeros(1, 4), torch.ones(1, 4))
        _, _, _, info = task.reward(*args, return_cache=True)
        self.assertTrue(info["feet"].requires_grad)
        self.assertTrue(torch.equal(info["choice"][0], task.safe_target(p, R)[0]))
        qgrad, = torch.autograd.grad(info["feet"][..., 0].sum(), q)
        self.assertTrue(torch.isfinite(qgrad).all() and qgrad.abs().sum() > 0)
        task.set_variant("B")
        valid = torch.ones(1, 4, dtype=torch.bool)
        locked = (info["feet"][..., :2].detach(), valid)
        with patch.object(task, "safe_target", side_effect=AssertionError("reward replanned")):
            accepted = task.reward(*args, locked=locked, score_mask=valid)[3]
            rejected = task.reward(*args, locked=locked, score_mask=~valid)[3]
        self.assertNotIn("choice", accepted)
        self.assertNotIn("feet", accepted)
        self.assertTrue(accepted["touchdown_reward"] > 0)
        self.assertEqual(rejected["touchdown_reward"].item(), 0.0)
        self.assertTrue(torch.equal(accepted["target_valid"], rejected["target_valid"]))

    def test_cached_critic_gaps_match_endpoint_and_gradients(self):
        from t1 import robot
        task = self.task_cls(seed=101, toys=96, variant="A1")
        p = torch.tensor([[0.5, 0.0, 0.38], [0.9, 0.02, 0.39]], requires_grad=True)
        R = torch.eye(3).expand(2, 3, 3)
        v = torch.zeros_like(p)
        q = task.home.repeat(2, 1).requires_grad_(True)
        before = (p.detach() - torch.tensor([0.10, 0.04, 0.0]), R, v, v, q.detach(), torch.zeros_like(q))
        state = (p, R, v, v, q, torch.zeros_like(q))
        a = torch.zeros(2, 12)
        c = torch.ones(2, 4)
        args = (before, state, a, a, torch.tensor([0.0, 0.5]), c, c)
        _, probes, radii = robot.toy_probes(p, R, q, whole_body=True)
        d = task.toy_field.query(probes) - radii
        ref = torch.stack([x.amin(-1) for x in (d[..., :2], d[..., 2:6], d[..., 6:])], -1)
        ref_grad = torch.autograd.grad(ref.sum(), (p, q))
        for sweep in (False, True):
            got = task.reward(*args, sweep=sweep, return_cache=True)[3]["end_gaps"]
            torch.testing.assert_close(got, ref, rtol=0, atol=0)
            grads = torch.autograd.grad(got.sum(), (p, q))
            for a_grad, b_grad in zip(grads, ref_grad):
                torch.testing.assert_close(a_grad, b_grad, rtol=0, atol=0)


def audit_layouts():
    """Run the full, deterministic four-leg target audit with python -m tests.test_index."""
    from t1.task import Task
    torch.set_num_threads(1)
    p = torch.zeros(726, 3)
    p[:, 0] = torch.arange(726) * 0.004
    p[:, 2] = 0.38
    R = torch.eye(3).expand(726, 3, 3)
    for count in (16, 64, 96):
        legs = fallback = 0
        for seed in range(101, 121):
            task = Task(seed=seed, toys=count)
            ref = task.safe_target(p, R, return_index=True)
            task.set_variant("A1")
            got = task.safe_target(p, R, return_index=True)
            for a, b in zip(got, ref):
                torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
            legs += ref[1].numel()
            fallback += task.toy_footprint.fallback_calls
        print(f"{count} toys: {legs} selections identical, {legs * 49} candidates, {fallback} fallback calls")


if __name__ == "__main__":
    audit_layouts()
