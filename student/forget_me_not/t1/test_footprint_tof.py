"""V25 sensor geometry, support, occlusion and failure cases without a simulator."""
import unittest

import numpy as np
import torch

from . import vision_dr
from .depth import FAR, POLICY_SHAPE, RAW_SHAPE, rotation
from .footprint_tof import ToFFootprints
from .tof_reduce import reduce_depth


def _scene(roll=0., pitch=0., block=None, *, drift=0., raw=False):
    """Independent optical pinhole cast onto a floor and an optional raised box."""
    h, w = RAW_SHAPE if raw else POLICY_SHAPE
    v, u = np.mgrid[:h, :w]
    right = ((u + .5) * 2 / w - 1) * np.tan(np.deg2rad(56.))
    down = ((v + .5) * 2 / h - 1) * np.tan(np.deg2rad(41.))
    body = rotation(np, roll, pitch, 0.)
    sensor = body @ rotation(np, 0., 7.5 + drift, 0.)
    origin = body @ np.array([.286, 0., -.014])
    rays = np.stack((np.ones_like(u), -right, -down), -1) @ sensor.T
    floor = (-.38 - origin[2]) / rays[..., 2]
    z = np.where((floor >= .25) & (floor < FAR), floor, FAR)
    floor_xyz = origin + floor[..., None] * rays
    if block is not None:
        x, y, height = block
        lo = (np.array([x - .035, y - .030, -.38]) - origin) / rays
        hi = (np.array([x + .035, y + .030, -.38 + height]) - origin) / rays
        enter = np.minimum(lo, hi).max(-1)
        leave = np.maximum(lo, hi).min(-1)
        z = np.where((enter <= leave) & (enter > .25), np.minimum(z, enter), z)
    return torch.tensor(z, dtype=torch.float32), torch.tensor(-body[2], dtype=torch.float32), floor_xyz


class ToFFootprintsTest(unittest.TestCase):
    def setUp(self):
        self.model = ToFFootprints()

    def test_projected_floor_is_gravity_level_and_spatially_distributed(self):
        for roll, pitch in ((0., 0.), (-8., 4.), (7., -5.)):
            with self.subTest(pose=(roll, pitch)):
                depth, gravity, xyz = _scene(roll, pitch)
                found = self.model(depth[None].requires_grad_(), gravity[None])[0]
                self.assertEqual(found.shape, (16, 3))
                self.assertFalse(found.requires_grad)
                self.assertFalse(found[12:].any())
                support = found[found[:, 2] > .99, :2].numpy()
                self.assertGreaterEqual(len(support), 8)
                self.assertGreater(np.ptp(support[:, 1]), .35)
                self.assertGreater(np.ptp(support[:, 0]), .15)
                # Compare with the analytical floor intersection of an actual
                # policy pixel. A radial-range interpretation cannot pass.
                delta = support[:, None, None] - xyz[None, :, :, :2]
                self.assertLess(np.linalg.norm(delta, axis=-1).min((1, 2)).max(), 2.e-6)

    def test_veto_side_and_clearance_with_raw_reduction(self):
        for y in (-.16, .16):
            raw, gravity, _ = _scene(4., 3., (.84, y, .05), raw=True)
            depth = torch.from_numpy(reduce_depth(np, raw.numpy()))
            found = self.model(depth[None], gravity[None])[0]
            good = found[found[:, 2] > 0, :2]
            bad = found[found[:, 2] < 0, :2]
            centre = torch.tensor([.84, y])
            self.assertGreater(len(good), 5)
            self.assertGreater(len(bad), 0)
            self.assertLess((bad - centre).norm(dim=-1).min(), .06)
            self.assertTrue(((bad[:, 1] * y) > 0.).all())
            self.assertGreater((good - centre).norm(dim=-1).min(), .05)

    def test_mount_error_and_holes_do_not_generate_phantom_contacts(self):
        depth, gravity, _ = _scene(-5., 3., drift=3.)
        depth[29:40, 25:45] = FAR
        depth[32, 48] = torch.nan
        found = self.model(depth.half()[None], gravity[None])
        self.assertEqual(found.dtype, torch.float32)
        self.assertTrue(torch.isfinite(found).all())
        self.assertFalse(found[:, 12:].any())
        self.assertTrue(found[0, :12, 2].gt(.8).any())

    def test_small_raised_object_under_seeded_v25_noise(self):
        n = 4
        camera = vision_dr.Episodes(n, 119, "v25")
        camera.light_probability = 0.
        p = camera.reset(np.ones(n, dtype=bool), vision_dr.V25_RAMP_STEPS)
        p["sigma"][:] = .05
        p["pixel_drop"][:] = .03
        scenes = [_scene(i-3., i-4., (.75, .12, .018), drift=p["pitch"][i], raw=True)
                  for i in range(n)]
        raw = np.stack([d.numpy() for d, _, _ in scenes])
        g = torch.stack([gravity for _, gravity, _ in scenes])
        z = torch.from_numpy(vision_dr.corrupt(np, p, np.arange(n), raw, None))
        found = self.model(z, g)
        distance = (found[..., :2] - torch.tensor([.75, .12])).norm(dim=-1)
        self.assertTrue(((found[..., 2] < 0.) & (distance < .06)).any(-1).all())
        self.assertTrue((found[..., 2].gt(0.).sum(-1) > 5).all())
        split = torch.cat([self.model(d, gravity) for d, gravity in zip(z.split(2), g.split(2))])
        torch.testing.assert_close(found, split)

    def test_bad_input_is_unknown_and_does_not_affect_other_lanes(self):
        depth, gravity, _ = _scene()
        values = [FAR, 0., .12, float("nan"), float("inf"), .52]
        batch = torch.stack([depth, *(torch.full_like(depth, z) for z in values), depth, depth])
        g = gravity.repeat(len(batch), 1)
        g[-2] = 0.
        g[-1, 0] = float("nan")
        out = self.model(batch, g)
        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(out[:1], self.model(depth[None], gravity[None]))
        self.assertFalse(out[1:].any())
        self.assertEqual(self.model(batch[:0], g[:0]).shape, (0, 16, 3))
        self.assertEqual(len(self.model.state_dict()), 0)
        with self.assertRaises(ValueError):
            self.model(torch.zeros(1, *RAW_SHAPE), gravity[None])
        with self.assertRaises(ValueError):
            self.model(depth[None], gravity)

    @unittest.skipUnless(torch.cuda.is_available(), "GPU only")
    def test_capture_replay_reloads_current_frame(self):
        depth, gravity, _ = _scene()
        module = self.model.cuda()
        d, g = depth[None].cuda(), gravity[None].cuda()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            module(d, g)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = module(d, g)
            graph.replay()
            self.assertTrue(out[..., 2].gt(0).any())
            d.fill_(FAR)
            graph.replay()
            self.assertFalse(out.any())
        torch.cuda.current_stream().wait_stream(stream)
