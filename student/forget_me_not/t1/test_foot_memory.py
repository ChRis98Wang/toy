"""Analytic sensor, motion, reset and ablation checks for Mix D."""
import contextlib
import io
import math
from types import SimpleNamespace
import unittest

import torch

from . import distill
from .distill_mix import schedule, VERSION
from .distill_policy import JointStudent
from .foot_memory import (BANK_SIZE, GRAVITY_TICKS, POINTS, SLOTS, TTL,
                          FootMemory, _advance, _gravity_at_exposure, _insert)
from .test_footprint_tof import _scene


class TestSupportHistory(unittest.TestCase):
    def setUp(self):
        self.memory = FootMemory()
        self.bank = torch.zeros(2, SLOTS, 4)

    def test_forward_motion_then_yaw_and_expiration(self):
        self.bank[0, 0] = torch.tensor([.8, .12, .9, 0.])
        self.bank[1, 0] = torch.tensor([.6, .15, -.9, TTL - .01])
        world = _advance(self.bank, torch.tensor([[.20, 0., math.pi/2], [0., 0., 0.]]))
        torch.testing.assert_close(world[0, 0], torch.tensor([.12, -.6, .9, .02]))
        self.assertFalse(world[1].any())
        self.assertFalse(world[0, 1:].any())

    def test_exposure_uses_past_gravity_and_pose(self):
        depth, g, _ = _scene(5., -2.)
        step = torch.zeros(2, GRAVITY_TICKS, 3)
        step[:, -2:, 0] = .01
        state = torch.zeros(2, BANK_SIZE)
        state[0, -6:-3] = g
        age = torch.full((2,), .04)
        bank = self.memory.points(self.memory.update(state, torch.zeros(2, 3), step,
                                                     depth.repeat(2, 1, 1), age, [0, 1]))
        # The camera exposed two ticks ago, before 2 cm of travel. The
        # other lane lacks an IMU history and must write nothing.
        direct = self.memory.sensor(depth[None], g[None])[0]
        mask = direct[:, 2] > 0.
        self.assertTrue(mask.any())
        torch.testing.assert_close(bank[0, :POINTS][mask, 0], direct[mask, 0] - .02)
        torch.testing.assert_close(bank[0, :POINTS][mask, 3], torch.full_like(direct[mask, 0], .04))
        self.assertFalse(bank[1].any())
        gravity = torch.zeros(1, GRAVITY_TICKS + 1, 3)
        gravity[0, -1, 0] = 1.
        self.assertAlmostEqual(_gravity_at_exposure(gravity, torch.tensor([.01]))[0, 0].item(), .5)

    def test_new_veto_rejects_stale_candidate_in_only_one_lane(self):
        self.bank[:, 0] = torch.tensor([.74, .12, .8, .3])
        self.bank[:, 1] = torch.tensor([.74, -.13, .8, .3])
        z = torch.zeros(2, POINTS, 3)
        z[0, 12] = torch.tensor([.72, .12, -.9])
        merged = _insert(self.bank, z, torch.zeros(2, 3), torch.zeros(2))
        self.assertFalse(merged[0, POINTS].any())
        torch.testing.assert_close(merged[0, POINTS+1], self.bank[0, 1])
        torch.testing.assert_close(merged[1, POINTS], self.bank[1, 0])
        read = self.memory.read(merged).view(2, 32, 4)
        self.assertEqual(read[0, :, 2].lt(0).sum(), 1)
        self.assertEqual(read[0, :, 2].gt(0).sum(), 1)
        self.assertEqual(read[1, :, 2].gt(0).sum(), 2)

    def test_occlusion_then_rear_support_and_no_renewal(self):
        depth, g, _ = _scene()
        gravity = g[None]
        step = torch.zeros(1, GRAVITY_TICKS, 3)
        state = torch.zeros(1, BANK_SIZE)
        state = self.memory.update(state, gravity, step, depth[None], torch.zeros(1), [0])
        visible = self.memory.points(state)[0].clone()
        self.assertTrue((visible[:, 2] > 0.).any())
        step[:, -1, 0] = .01
        # Later frames contain no returns. A simulated one metre translation
        # must move the original patch into the rear reading area.
        for tick in range(1, 101):
            state = self.memory.update(state, gravity, step, torch.zeros_like(depth[None]),
                                       torch.zeros(1), [0] if tick % 5 == 0 else [])
        points = self.memory.points(state)
        read = self.memory.read(points).view(32, 4)
        success = (read[:, 0] < 0.) & (read[:, 2] > 0.)
        self.assertTrue(success.any())
        torch.testing.assert_close(read[success, 3], torch.full_like(read[success, 3], 2.))
        xy = read[success, :2] + torch.tensor([1., 0.])
        self.assertLess(torch.cdist(xy, visible[visible[:, 2] > 0, :2]).amin(-1).amax(), 1.e-5)
        for _ in range(21):
            state = self.memory.update(state, gravity, step, depth[None], torch.zeros(1), [])
        self.assertFalse(self.memory.points(state).any())

    def test_history_only_affects_all_and_zero_fallback_is_exact(self):
        self.bank[:, POINTS+2] = torch.tensor([-.19, .15, .79, 1.4])
        self.bank[1, POINTS+9] = torch.tensor([-.19, .18, -.7, .95])
        sensors = torch.randn(2, 49)
        with torch.no_grad():
            self.memory.mapper[-1].weight.normal_(0., .1)
        all_read = self.memory.read(self.bank)
        correction = self.memory(all_read, sensors)
        self.assertTrue((correction.abs() > 0.).any())
        self.assertTrue((correction.abs() <= .08).all())
        self.memory.read_mode = "latest"
        self.assertFalse(self.memory(self.memory.read(self.bank), sensors).any())
        self.bank[:, 0] = torch.tensor([.31, -.11, .82, .03])
        self.assertTrue(self.memory.read(self.bank).any())
        self.memory.read_mode = "off"
        self.assertFalse(self.memory(self.memory.read(self.bank), sensors).any())

    def test_d_cli_resume_and_evaluation(self):
        cli = ["--toy-root", ".", "--fresh-mix", "--legacy-mix", "--fast-distill", "--teacher", "teacher.pt"]
        args = distill.options(cli + ["--variant", "D"])
        self.assertEqual(args.variant, "D")
        spec = distill._mixed_resume(args, {}, {}, None)
        self.assertEqual(schedule(spec, args.seed, args.layout_iters, 1).beta, 0.)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            distill.options(cli + ["--foot-read", "off"])
        for choice in ("all", "latest", "off"):
            parsed = distill.options(["--toy-root", ".", "--eval-student", "student.pt",
                                      "--eval-full-dr", "--foot-read", choice])
            self.assertEqual(parsed.foot_read, choice)
        args.fresh_mix = False
        saved = dict(curriculum=VERSION, mixed_variant="D", dagger_mse=True, mixed_schedule=spec)
        ck = dict(iteration=183)
        model = SimpleNamespace(plan_action=None, foot_memory=self.memory)
        self.assertEqual(distill._mixed_resume(args, saved, ck, model), spec)
        with self.assertRaises(ValueError):
            distill._mixed_resume(args, dict(saved, mixed_variant="C"), ck, model)
        with self.assertRaises(ValueError):
            JointStudent(foot_memory=True)
