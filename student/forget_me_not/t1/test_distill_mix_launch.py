# Toy Trot mixed distillation, adapted from ChRis98Wang/forget-me-not eac8f39.
"""Mixed launches must preserve a common source despite independent job lifetimes."""
from dataclasses import asdict
import json
import shlex
import unittest
from unittest.mock import patch

import torch

from . import distill, distill_plan, distill_variant, test_distill_plan_cli
from .distill_course import Course
from .distill_policy import JointStudent


class MixedLaunchTest(unittest.TestCase):
    def setUp(self):
        test_distill_plan_cli.PlanForkTest.setUp(self)
        ck = torch.load(self.original, map_location="cpu", weights_only=True)
        ck["config"].update(curriculum="student_v2", course_max_toys=80, adaptive_course=True,
                            progressive_dr=True, progressive_timeout=True, calibration_layouts=3,
                            finish_lead_m=.15, fan_fov_deg=112, toy_shapes="rich", toys=4,
                            dr_profile="deploy", teacher_toys=64, adaptive_speed=True)
        course = Course.start(80, adaptive=True, progressive_dr=True, progressive_timeout=True,
                              finish_lead_m=.15, fan_fov_deg=112, toy_shapes="rich", contact_cone="elliptic")
        course.layout, course.layout_steps, course.level = 92, 3, 3
        ck["course"] = asdict(course)
        torch.save(ck, self.original)

    def test_pair_from_same_source_and_only_launch_primary(self):
        digest = distill.digest(self.original)
        with patch.object(distill_variant, "VARIANT", "B"), patch.object(distill_plan.os, "execv") as launch:
            distill_plan.main(self.pair, mixed=True)
            launch.assert_called_once()
            self.assertEqual(distill.options(launch.call_args.args[1][3:]).out, self.b)
        self.assertEqual(distill.digest(self.original), digest)
        for variant, folder in (("A", self.a), ("B", self.b)):
            with self.subTest(variant=variant):
                info = json.loads((folder / "mixed_fork.json").read_text())
                self.assertEqual((info["variant"], info["source_sha256"]), (variant, digest))
                ck = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
                self.assertEqual(JointStudent.from_payload(ck).plan_action is not None, variant == "B")
                self.assertNotIn("course", ck)
                self.assertEqual(ck["config"]["curriculum"], "mixed_v1")
                self.assertEqual(ck["config"]["mixed_schedule"], dict(start=2276, end=10000, layout0=93))
                self.assertEqual(info["mixed_schedule"], ck["config"]["mixed_schedule"])
                for name in ("adaptive_course", "demo_fraction", "calibration_layouts"):
                    self.assertNotIn(name, ck["config"])
                args = distill.options(shlex.split(info["resume"])[3:])
                self.assertEqual(args.out, folder)
                self.assertEqual(args.robot_mesh_dir, self.mesh)
                self.assertEqual(args.teacher[0].read_bytes(), b"fixed")
                self.assertTrue(args.precision_distill)
                self.assertFalse(args.plateau_assist)
                for name in ("seed", "layout_iters", "teacher_only_iters", "anneal_iters", "steps", "num_envs"):
                    self.assertEqual(getattr(args, name), ck["config"][name])

    def test_control_branch_and_rejected_overrides(self):
        (self.run / "sizing.json").rename(self.run / "plan_fork.json")
        with patch.object(distill_variant, "VARIANT", "A"), patch.object(distill_plan.os, "execv") as launch:
            for extra in (["--control-out", str(self.a)], ["--no-precision-distill"], ["--plateau-assist"]):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    distill_plan.main(self.argv + extra, mixed=True)
            distill_plan.main(self.argv + ["--prepare-only"], mixed=True)
            launch.assert_not_called()
        info = json.loads((self.b / "mixed_fork.json").read_text())
        self.assertEqual(info["variant"], "A")
        self.assertFalse(info["plan_action"])

    def test_both_directories_rollback_on_second_save_failure(self):
        def save(path, payload):
            if path.parent == self.b:
                raise OSError("storage full")
            torch.save(payload, path)

        with patch.object(distill_variant, "VARIANT", "B"), patch.object(distill, "save", side_effect=save):
            with self.assertRaises(OSError):
                distill_plan.main(self.pair + ["--prepare-only"], mixed=True)
        self.assertFalse(self.a.exists() or self.b.exists())
