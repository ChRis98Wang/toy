"""Integration checks use the real mjlab CPU physics path, no graphics or cloud access."""

import math
import unittest

import torch

from t1.course import layout
from t1.gait import Trot
from t1.learner import Learner
from t1.sim import Simulator, create_model
from t1.task import Task
from t1.train import stack, statistics


class TestTask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.task = Task()

    def test_phase(self):
        gait = Trot("cpu")
        p = torch.arange(1000) * 0.001
        stance, wave, _ = gait.clock(p)
        self.assertTrue(torch.equal(stance[:, 0], stance[:, 3]))
        self.assertTrue(torch.equal(stance[:, 1], stance[:, 2]))
        self.assertTrue(torch.allclose(wave[:, 0].roll(500), wave[:, 1], atol=2e-6))
        self.assertAlmostEqual(float(stance[:, 0].float().mean()), gait.duty, delta=0.002)
        self.assertTrue(bool((stance.sum(-1) >= 2).all()))
        self.assertEqual(gait.reference(p).shape, (1000, 12))

    def test_layout_and_terrain(self):
        task = self.task
        self.assertEqual(len(task.toys), 112)
        self.assertNotEqual(layout(8), task.toys)
        self.assertEqual(layout(7), task.toys)
        m, _ = create_model(task.toys)
        locations = torch.tensor([[t.x, t.y] for t in task.toys])
        tops = torch.tensor([t.h for t in task.toys])
        for i in range(len(task.toys)):
            g = m.geom(f"toy_{i:03d}")
            self.assertEqual(int(g.bodyid[0]), 0)
            self.assertTrue(torch.allclose(torch.tensor(g.pos[:2]).float(), locations[i]))
        self.assertTrue((task.hm.query_nearest(locations) - tops).abs().max() < 0.005)
        self.assertTrue(task.hm.query_support(locations).max() < 0.3)
        xy = torch.tensor([[0.18, 0.16], [0.18, -0.16], [-0.18, 0.135], [-0.18, -0.135]])
        self.assertTrue((task.hm.query_nearest(xy) == 0).all())
        point = torch.cat((locations[:3], tops[:3, None] + 0.03), -1).requires_grad_()
        d, n = task.field.query(point, normal=True)
        d.sum().backward()
        self.assertTrue(torch.allclose(point.grad, n, atol=0.001))

    def test_physics_update(self):
        torch.manual_seed(7)
        env = Simulator(self.task, 4, "cpu", mixed_start=True)
        learner = Learner(self.task, "cpu", hidden=32)
        before = {k: [p.detach().clone() for p in v.parameters()] for k, v in learner.models.items()}
        rows, infos = [], []
        for _ in range(40):
            row, info = env.step(0.1 * torch.randn(4, 12))
            rows.append(row)
            infos.append(info)
        b = stack(rows)
        metrics = statistics(self.task, b, stack(infos))
        self.assertTrue(all(n > 0 for n in metrics["per_foot"]))
        self.assertGreater(metrics["toy_contact_steps"], 0)
        self.assertGreater(metrics["field_landings"], 0)
        # Net upward contact force over 0.8 s approximately supports weight.
        fz = b["forces"][..., 2].sum(-1).mean().item()
        self.assertAlmostEqual(fz, env.model.body_mass.sum() * 9.81, delta=40.0)
        self.assertEqual(learner.policy_batch, 2048)
        # Keep the full 32-step graph but bound memory on CPU-only test hosts.
        learner.policy_batch = 16
        losses = learner.update(b)
        self.assertEqual(losses["bptt_steps"], 32)
        self.assertEqual(losses["imagination_batch"], 16)
        self.assertEqual(losses["wm_window"], 8)
        self.assertTrue(all(math.isfinite(v) for v in losses.values()))
        self.assertGreater(losses["fpm_label_share"], 0)
        for name, model in learner.models.items():
            self.assertTrue(
                any(not torch.equal(x, y) for x, y in zip(before[name], model.parameters())), name
            )
        self.assertEqual(self.task.wm_dim, 246)
        self.assertEqual(self.task.joint_mask.shape, (13, 14))
        self.assertEqual(int(self.task.joint_mask[:, [9, 13]].sum()), 2)
        self.assertEqual(b["wheel_forces"].shape, (40, 4, 2, 4, 3))
        self.assertEqual(b["wheel_toy_hit"].shape, (40, 4, 2, 4))
        self.assertEqual(learner.wm.jmask.shape, (21, 14))
        self.assertEqual(b["forces"].shape, (40, 4, 13, 3))


if __name__ == "__main__":
    unittest.main()
