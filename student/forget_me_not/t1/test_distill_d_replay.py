"""Exercise the same Mix D commands at collection, packed update and deployment."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from . import train
from .distill_frames import DepthFrames
from .distill_loss import update_student
from .distill_policy import FORMAT, JointController, JointStudent
from .packed import packed_replay
from .test_footprint_tof import _scene


class FootMemoryReplayTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(758)
        self.model = JointStudent(sync_read=True, foot_memory=True).eval()
        # Move old support ~2 cm closer per tick to distinguish historical
        # points from fresh ones, even on a synthetic repeating floor.
        with torch.no_grad():
            self.model.actor.odo_head.bias[0] = 2.
        # A full arrival, staggered updates, and some ticks with no new frame.
        # Lane 1 ends at tick 2 and receives no new camera data until tick 6.
        fresh = torch.zeros(9, 3, dtype=torch.bool)
        fresh[0] = True
        fresh[[3, 7], 0] = True
        fresh[6, 1] = True
        fresh[[4, 7], 2] = True
        done = torch.zeros_like(fresh)
        done[2, 1] = True
        age = torch.full_like(fresh, .04, dtype=torch.float32)
        age[0] = 0.  # No previous IMU history available on the first exposure.
        for t in range(1, len(age)):
            age[t, ~fresh[t]] = age[t - 1, ~fresh[t]] + .02
        depth, gravity, _ = _scene(block=(.84, .16, .05))
        p = .03 * torch.randn(*fresh.shape, 44)
        p[..., 3:6] = gravity
        phase = torch.arange(len(p))[:, None] * (.02 * 3.2 * torch.pi * 2.)
        p[..., -2], p[..., -1] = phase.sin(), phase.cos()
        self.batch = dict(proprio=p, command=torch.tensor([1., .1, 0., 1., 12.]).repeat(*fresh.shape, 1),
                          depth=depth.repeat(*fresh.shape, 1, 1), depth_age_s=age, fresh=fresh, done=done)

    @torch.no_grad()
    def collect(self):
        model, batch = self.model, self.batch
        state = model.initial(3)
        fast = state.clone()
        reads, choices, outputs = [], [], []
        for t, done in enumerate(batch["done"]):
            obs = {k: batch[k][t] for k in ("proprio", "command", "depth", "fresh", "depth_age_s")}
            ids = obs["fresh"].nonzero(as_tuple=True)[0]
            before = state.clone()
            mean, updated, aux = model.act(**obs, state=state)
            torch.testing.assert_close(state, before, rtol=0., atol=0.)
            action, fast, choice = model.sample_inplace(obs, fast, ids)
            torch.testing.assert_close(choice, aux["choice"])
            torch.testing.assert_close(action, mean, rtol=1.e-4, atol=5.e-6)
            torch.testing.assert_close(fast, updated, rtol=1.e-4, atol=5.e-6)
            points = model.foothold_points(fast)
            self.assertEqual(points.shape, (3, 384, 4))
            active = points[..., 2].ne(0.).any(-1)
            self.assertEqual(active.tolist(), [True, not (3 <= t < 6), True])
            cached = model.foot_memory.cached(fast).clone()
            torch.testing.assert_close(cached, model.foot_memory.read(points), rtol=0., atol=0.)
            reads.append(cached)
            choices.append(choice.clone())
            outputs.append(mean)
            fast[done] = 0.
            state = updated.masked_fill(done[:, None], 0.)
        batch.update(choice=torch.stack(choices), foot_read=torch.stack(reads))
        self.assertEqual(batch["foot_read"].shape, (9, 3, 128))
        self.assertTrue((batch["foot_read"][..., 2::4] > 0.).any())
        self.assertTrue((batch["foot_read"][..., 2::4] < 0.).any())
        self.assertTrue((batch["foot_read"][-1, 0, 3::4] > .15).any())
        return torch.stack(outputs)

    def test_zero_initial_mapper_matches_c_and_learns_in_packed_update(self):
        model, batch = self.model, self.batch
        actual = self.collect()
        control = JointStudent(sync_read=True).eval()
        control.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("foot_memory.")})
        baseline = {k: v for k, v in batch.items() if k != "foot_read"}
        with torch.no_grad():
            reference = train.replay(control, control.initial(3), baseline)["mean"]
        torch.testing.assert_close(actual, reference, rtol=0., atol=0.)

        # Reproduce accelerated training storage and split the last microbatch.
        frames = DepthFrames()
        for image, fresh in zip(batch.pop("depth"), batch["fresh"]):
            ids = fresh.nonzero(as_tuple=True)[0]
            frames.append(image, ids, ids.tolist())
        batch.update(depth_frames=frames.pack(), teacher=model.home + .08 * torch.randn_like(actual),
                     valid=torch.ones_like(batch["done"]), takeover=torch.zeros_like(batch["done"]),
                     motion=torch.zeros(9, 3, 3))
        weight = model.foot_memory.mapper[-1].weight
        self.assertFalse(weight.any())
        stats = update_student(model, train.make_optimizer(model, 1.e-3), model.initial(3), batch,
                               batch_envs=2, dagger_mse=True)
        self.assertEqual(stats["student_updates"], 1)
        self.assertGreater(weight.grad.abs().max().item(), 0.)
        self.assertGreater(weight.abs().max().item(), 0.)

    def test_nonzero_mapper_replays_same_actions_and_restores_from_checkpoint(self):
        model, batch = self.model, self.batch
        with torch.no_grad():
            model.foot_memory.mapper[-1].weight.normal_(0., .1)
        actual = self.collect()
        # Privileged training labels must not be consumed by the actor.
        batch["terrain_target"] = torch.full((9, 3, 324), float("nan"), requires_grad=True)
        batch["foothold_delta"] = torch.full((9, 3, 4, 2), float("nan"), requires_grad=True)
        packed = packed_replay(model, model.initial(3), batch)["mean"]
        torch.testing.assert_close(packed, actual, rtol=1.e-4, atol=5.e-6)
        with self.assertRaisesRegex(ValueError, "read"):
            packed_replay(model, model.initial(3), {k: v for k, v in batch.items() if k != "foot_read"})
        weights = model.foot_memory.mapper[-1].weight
        grad, terrain, plan = torch.autograd.grad(
            packed.sum(), (weights, batch["terrain_target"], batch["foothold_delta"]), allow_unused=True)
        self.assertGreater(grad.abs().max().item(), 0.)
        self.assertIsNone(terrain)
        self.assertIsNone(plan)
        online = train.replay(model, model.initial(3), batch)["mean"]
        torch.testing.assert_close(grad, torch.autograd.grad(online.sum(), weights)[0], rtol=2.e-4, atol=2.e-5)

        config = dict(sync_read=True, gait="trot-precision", mixed_variant="D",
                      foot_memory="tof_support_v1", dagger_mse=True)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "student.pt"
            torch.save(dict(format=FORMAT, student=model.state_dict(), profile="small",
                            frequency=3.2, config=config), path)
            restored = JointController.from_checkpoint(path).policy
        with torch.no_grad():
            restored_actions = train.replay(restored, restored.initial(3), batch)["mean"]
            model.foot_memory.mapper[-1].weight.zero_()
            disabled = train.replay(model, model.initial(3), batch)["mean"]
        torch.testing.assert_close(restored_actions, actual, rtol=1.e-4, atol=5.e-6)
        self.assertGreater((actual - disabled).abs().max().item(), 1.e-6)
