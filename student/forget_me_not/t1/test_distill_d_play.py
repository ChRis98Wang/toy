"""Mix D display geometry without a GPU, viewer or simulator."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .distill_play import _project_footholds, options, save_frames
from .foot_memory import POINTS


class FootMemoryPlayTest(unittest.TestCase):
    def setUp(self):
        # Heading +90 degrees, pitch 30. Only heading should affect memory XY.
        a, b = np.cos(np.pi / 12) / np.sqrt(2.), np.sin(np.pi / 12) / np.sqrt(2.)
        self.qpos = np.array([2., -1., .4, a, -b, b, a])
        self.points = np.zeros((2 * POINTS, 4))
        self.points[0] = [.3, .1, .8, .12]
        self.points[POINTS - 1] = [.1, -.2, -.4, .12]
        self.points[POINTS] = [.3, .1, .7, .23]
        self.points[-1] = [np.nan, 0., .9, .23]

    def test_current_heading_and_memory_slots(self):
        before = self.points.copy()
        xy, new, veto = _project_footholds(self.points, self.qpos, "all", True)
        np.testing.assert_allclose(xy, [[1.9, -.7], [2.2, -.9], [1.9, -.7]])
        np.testing.assert_array_equal(new, [True, True, False])
        np.testing.assert_array_equal(veto, [False, True, False])
        np.testing.assert_array_equal(self.points, before)

    def test_layer_selection(self):
        cli = ["--toy-root", ".", "--checkpoint", "student.pt"]
        defaults = options(cli)
        self.assertEqual((defaults.footholds, defaults.veto), ("all", True))
        for mode, expected in (("latest", [True]), ("history", [False]), ("off", [])):
            args = options(cli + ["--footholds", mode, "--no-veto"])
            _, new, veto = _project_footholds(self.points, self.qpos, args.footholds, args.veto)
            self.assertFalse(veto.any())
            np.testing.assert_array_equal(new, expected)

    def test_headless_dump_keeps_control_time_alignment(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "rollout.npz"
            frames = [dict(fresh=t == 0, foot_read=np.full((32, 4), t), foot_bank=np.full((384, 4), t))
                      for t in range(3)]
            save_frames(path, frames, .02)
            with np.load(path) as raw:
                np.testing.assert_allclose(raw["time_s"], [0., .02, .04])
                self.assertEqual(raw["foot_bank"].shape, (3, 384, 4))
                self.assertEqual(raw["foot_read"].shape, (3, 32, 4))
                np.testing.assert_array_equal(raw["foot_read"][:, 0, 0], [0, 1, 2])
