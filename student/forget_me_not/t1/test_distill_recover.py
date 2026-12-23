"""Recovery of a sized pair is explicit and must never silently create a new run."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shlex
import tempfile
import unittest
from unittest.mock import patch

import torch

from . import distill, distill_pair
from .distill_policy import FORMAT
from .distill_recover import recover_commands


class RecoverTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = root = Path(scratch.name)
        self.out = root / "pair run"
        (root / "assets").mkdir()
        xml = root / "assets/t1.xml"
        xml.write_bytes(b"robot")
        resume = {}
        for variant in "AB":
            folder = self.out / variant
            folder.mkdir(parents=True)
            frozen = folder / "frozen_teacher.pt"
            frozen.write_bytes(b"teacher")
            sha = distill.digest(frozen)
            cfg = dict(task=distill.TASK, preset=distill.SYNC_PRESET, curriculum="mixed_v1",
                       mixed_variant=variant, teacher_iteration=22408, teacher_toys=80,
                       plan_action=variant == "B", teacher_sha256=sha, robot_sha256=distill.digest(xml),
                       vision_geometry={"renderer": "warp_toy_mesh"}, num_envs=2688, steps=128,
                       layout_iters=25, teacher_only_iters=63, anneal_iters=312, seed=31517,
                       mixed_schedule=dict(start=0, end=10000, layout0=0, warmup=63, anneal=312))
            torch.save(dict(config=cfg, precision_distill=True, format=FORMAT, iteration=77,
                            student={"w": torch.ones(1)}, auxiliary={"xy": 1}, optimizer={"state": 1}),
                       folder / "latest.pt")
            resume[variant] = shlex.join(["bash", "/untrusted", "resume", "--resume", "/no",
                                          "--steps", "128", "--seed", "31517", "--until", "10000",
                                          "--num-envs", "2688", "--stop-after", "6", "--no-tensorboard"])
        (self.out / "sizing.json").write_text(json.dumps(dict(
            chosen=dict(num_envs=2688, batch_envs=128), teacher_sha256=sha, resume=resume)))

    def test_pair_resume(self):
        pair = recover_commands(self.root, self.out, ["A", "B"])
        for variant in "AB":
            cmd = pair[variant]
            self.assertEqual(cmd[:3], ["bash", str(self.root / "distill.sh"), "resume"])
            self.assertNotIn("/untrusted", cmd)
            args = distill.options(["--toy-root", str(self.root), *cmd[3:]])
            self.assertEqual(args.resume, self.out / variant / "latest.pt")
            self.assertEqual((args.seed, args.num_envs, args.steps, args.layout_iters, args.batch_envs,
                              args.until, args.teacher_iteration), (31517, 2688, 128, 25, 64, 10000, 22408))
            self.assertIsNone(args.stop_after)
            self.assertFalse(args.fresh_mix)
            self.assertNotIn("--resize-mixed-from", cmd)

    def test_only_a_shrinks_on_request_without_rewriting_pair(self):
        path = self.out / "A/latest.pt"
        ck = torch.load(path, weights_only=True)
        torch.save(dict(ck, iteration=183, steps_collected=62963712), path)
        before = {p: p.read_bytes() for p in self.out.rglob("*") if p.is_file()}
        gpu = dict(index=3, uuid="GPU-test", total_mib=24564, free_mib=24000)
        with patch.object(distill_pair, "gpu_info", return_value=gpu) as cards, redirect_stdout(StringIO()) as output:
            distill_pair.main(["--recover", "--toy-root", str(self.root), "--out", str(self.out),
                               "--gpus", "3", "5", "--only", "A", "--num-envs", "2048"])
        cards.assert_called_once_with(3)
        cmd = shlex.split(output.getvalue())
        self.assertEqual(cmd[0], "A")
        args = distill.options(["--toy-root", str(self.root), *cmd[cmd.index("resume")+1:]])
        self.assertEqual(args.resume, path)
        self.assertEqual((args.resize_mixed_from, args.num_envs, args.steps, args.batch_envs), (2688, 2048, 128, 64))
        self.assertEqual({p: p.read_bytes() for p in self.out.rglob("*") if p.is_file()}, before)

    def test_repeated_recovery_uses_each_checkpoint_size(self):
        path = self.out / "A/latest.pt"
        ck = torch.load(path, weights_only=True)
        ck["config"]["num_envs"] = 2048
        torch.save(dict(ck, mixed_initial_envs=2688, steps_collected=76*2688*128 + 2048*128), path)
        pair = recover_commands(self.root, self.out, ["A", "B"])
        for variant, expected in (("A", "2048"), ("B", "2688")):
            cmd = pair[variant]
            self.assertEqual(cmd[cmd.index("--num-envs") + 1], expected)
            self.assertNotIn("--resize-mixed-from", cmd)
        pair = recover_commands(self.root, self.out, ["A", "B"], num_envs=2048)
        self.assertNotIn("--resize-mixed-from", pair["A"])
        self.assertIn("--resize-mixed-from", pair["B"])
        cmd = recover_commands(self.root, self.out, ["A"], num_envs=1536)["A"]
        self.assertEqual(cmd[cmd.index("--resize-mixed-from") + 1], "2048")
        for invalid in (True, 0, -1, 1.5, 2049, 2688, 4096):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                recover_commands(self.root, self.out, ["B", "A"], num_envs=invalid)

    def test_shrink_does_not_bypass_sizing_validation(self):
        path = self.out / "A/latest.pt"
        ck = torch.load(path, weights_only=True)
        ck["config"]["num_envs"] = 2048
        for extra in (dict(steps_collected=1), dict(mixed_initial_envs=2688),
                      dict(mixed_initial_envs=3000, steps_collected=1),
                      dict(mixed_initial_envs=2688.0, steps_collected=1)):
            torch.save(dict(ck, **extra), path)
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                recover_commands(self.root, self.out, ["A"], num_envs=1536)
        torch.save(dict(ck, mixed_initial_envs=2688, steps_collected=76*2688*128 + 2048*128), path)
        manifest = self.out / "sizing.json"
        sizing = json.loads(manifest.read_text())
        sizing["resume"]["A"] = sizing["resume"]["A"].replace("--num-envs 2688", "--num-envs 2048")
        manifest.write_text(json.dumps(sizing))
        with self.assertRaises(ValueError):
            recover_commands(self.root, self.out, ["A"], num_envs=1536)

    def test_missing_or_changed_never_restarts(self):
        (self.out / "B/latest.pt").unlink()
        with self.assertRaises(ValueError):
            recover_commands(self.root, self.out, ["A", "B"])
        (self.out / "A/frozen_teacher.pt").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            recover_commands(self.root, self.out, ["A"])

    def test_done_or_wrong_variant(self):
        path = self.out / "A/latest.pt"
        ck = torch.load(path, weights_only=True)
        torch.save(dict(ck, iteration=10000), path)
        self.assertEqual(recover_commands(self.root, self.out, ["A"]), {})
        torch.save(ck, self.out / "B/latest.pt")
        with self.assertRaises(ValueError):
            recover_commands(self.root, self.out, ["B"])
