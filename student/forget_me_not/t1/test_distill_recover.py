"""Recovery of a sized pair is explicit and must never silently create a new run."""
import json
from pathlib import Path
import shlex
import tempfile
import unittest

import torch

from . import distill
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
