"""Mix C has the same map boundaries as A but only student actions."""
import contextlib
import io
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from . import distill
from .distill_mix import VERSION, schedule


class AutonomousMix(unittest.TestCase):
    cli = ["--toy-root", ".", "--fresh-mix", "--legacy-mix", "--fast-distill", "--teacher", "teacher.pt",
           "--teacher-toys", "80", "--teacher-iteration", "22408", "--variant", "C"]

    def test_matched_layout_and_resume(self):
        a = distill.options(self.cli + ["--variant", "A"])
        c = distill.options(self.cli)
        baseline = distill._mixed_resume(a, {}, {}, None)
        spec = distill._mixed_resume(c, {}, {}, None)
        self.assertTrue(c.progressive_dr and c.fused_tof and c.teacher_graph)
        self.assertFalse(c.precision_distill or c.adaptive_course or c.calibrate_course)
        self.assertEqual((c.teacher_only_iters, c.anneal_iters, c.demo_fraction), (0, 0, 0))
        self.assertEqual((c.swing_weight, c.delta_weight), (1., 0.))
        self.assertFalse(distill._aux_config(c, {}))
        for i in range(1, 10002, 7):
            layout = schedule(baseline, a.seed, a.layout_iters, i)
            self.assertEqual(schedule(spec, c.seed, c.layout_iters, i), replace(layout, beta=0.))
        saved = dict(curriculum=VERSION, mixed_schedule=spec, mixed_variant="C", dagger_mse=True)
        with TemporaryDirectory() as root:
            ck = Path(root) / "latest.pt"
            ck.touch()
            (ck.parent / "frozen_teacher.pt").touch()
            opts = distill.options(["--toy-root", ".", "--resume", str(ck), "--fast-distill",
                                    "--preset", "trot-precision-sync", "--until", "10000"])
            model = SimpleNamespace(plan_action=None)
            self.assertEqual(distill._mixed_resume(opts, saved, dict(iteration=183), model), spec)
            self.assertFalse(opts.adaptive_course or opts.teacher_only_iters or opts.anneal_iters)
            self.assertEqual(distill._imitation_config(opts, saved), {})
            for mismatch in (dict(mixed_schedule=baseline), dict(mixed_variant="A"), dict(dagger_mse=False)):
                with self.assertRaises(ValueError):
                    distill._mixed_resume(opts, dict(saved, **mismatch), dict(iteration=183), model)

    def test_no_other_supervision(self):
        for extra in (["--precision-distill"], ["--risk-weight", ".01"], ["--vision-dr", "off"],
                      ["--foothold-weight", ".01"], ["--delta-weight", ".3"], ["--demo-fraction", ".1"],
                      ["--preset", "trot-precision"], ["--swing-weight", "2"], ["--teacher-only-iters", "10"]):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                distill.options(self.cli + extra)
