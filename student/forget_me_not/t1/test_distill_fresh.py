"""Cold-start Mix A/B should only differ at the swing mapper."""
import contextlib
import io
import unittest
from types import SimpleNamespace

import torch

from . import distill, distill_pair
from .distill_mix import schedule
from .distill_policy import JointStudent


class FreshMixTest(unittest.TestCase):
    base = ["--toy-root", ".", "--variant", "A", "--fresh-mix", "--legacy-mix", "--fast-distill", "--teacher", "teacher.pt",
            "--teacher-toys", "80", "--teacher-iteration", "22408", "--teacher-sha256", "a" * 64]

    def test_schedule_warmup_handoff_and_teacher(self):
        args = distill.options(self.base)
        self.assertEqual((args.preset, args.batch_envs, args.steps, args.layout_iters, args.until),
                         ("trot-precision-sync", 64, 128, 25, 10000))
        self.assertTrue(args.precision_distill and args.progressive_dr and args.teacher_graph and args.fused_tof)
        self.assertFalse(args.demo_fraction or args.calibrate_course or args.adaptive_course)
        spec = distill._mixed_resume(args, {}, {}, None)
        self.assertEqual(spec, dict(start=0, end=10000, layout0=0, warmup=63, anneal=312))
        previous = 1.
        levels = set()
        for i in range(1, 10007):
            s = schedule(spec, args.seed, args.layout_iters, i)
            if s.beta != previous:
                self.assertLess(s.beta, previous)
                self.assertEqual(s.layout_steps, 0)
            previous = s.beta
            levels.add(s.toys)
            if i <= 63:
                self.assertEqual(s.beta, 1.)
            elif i <= 375:
                self.assertTrue(.25 < s.beta < 1.)
            else:
                beta = .25 if i <= 1000 else .15 if i <= 3000 else .08 if i <= 6000 else .03 if i <= 8500 else 0.
                self.assertEqual(s.beta, beta)
        self.assertEqual(levels, {4, 8, 12, 16, 24, 32, 48, 64, 80})
        teacher = dict(iteration=22408, toys=80, sha256="a"*64, settings=dict(gait="trot-precision"),
                       fan_fov_deg=112, finish_lead_m=.15, toy_shapes="rich")
        distill._check_teacher(args, SimpleNamespace(**teacher))
        for key, value in (("iteration", 14742), ("sha256", "b"*64), ("toys", 64)):
            with self.assertRaises(ValueError):
                distill._check_teacher(args, SimpleNamespace(**dict(teacher, **{key:value})))

    def test_no_incompatible_cli(self):
        for extra in (["--toys", "4"], ["--resume", "latest.pt"], ["--demo-fraction", ".125"],
                      ["--plateau-assist"], ["--no-precision-distill"], ["--foothold-weight", "0"],
                      ["--vision-dr", "off"], ["--stop-after", "10001"]):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                distill.options(self.base + extra)

    def test_play_defaults_to_checkpoint_map(self):
        from .distill_play import configuration, options
        args = distill.options(self.base)
        spec = distill._mixed_resume(args, {}, {}, None)
        cfg = dict(toys=16, seed=31517, layout_iters=25, mixed_schedule=spec)
        ck = dict(config=cfg, iteration=22)
        cli = ["--toy-root", ".", "--checkpoint", "student.pt"]
        play = configuration(options(cli), ck)
        self.assertEqual((play.seed, play.toys, play.full_share, play.heavy_probability), (31518, 48, .25, .30))
        manual = configuration(options(cli + ["--toys", "80", "--seed", "123"]), ck)
        self.assertEqual((manual.seed, manual.toys), (123, 80))

    def test_identical_initialization_and_adam_ownership(self):
        configs = []
        for variant in "AB":
            args = distill.options(self.base + ["--variant", variant, "--device", "cpu"])
            torch.manual_seed(args.seed)
            model = JointStudent(sync_read=True)
            opt, heads = distill._training_modules(model, args, SimpleNamespace(risk_mix=1.))
            if variant == "B":
                distill._add_plan_action(model, 3.2, heads, opt)
                self.assertIs(model.plan_action.predictor, heads.foothold)
                self.assertEqual(model.plan_action.mapper[-1].weight.abs().max(), 0)
            params = [id(p) for group in opt.param_groups for p in group["params"]]
            self.assertEqual(len(params), len(set(params)))
            self.assertTrue(set(id(p) for p in heads.parameters()).issubset(params))
            configs.append((model.state_dict(), heads.state_dict(), torch.random.get_rng_state()))
        for a, b in zip(*configs):
            if isinstance(a, dict):
                for key in a:
                    self.assertTrue(torch.equal(a[key], b[key]), key)
            else:
                self.assertTrue(torch.equal(a, b))


class PairTest(unittest.TestCase):
    def test_probe_protocol(self):
        args = distill.options([v for v in FreshMixTest.base if v != "--legacy-mix"] + distill_pair.PROBE)
        _, _, _, sampler = distill._adaptive_schedule(args, {}, None)
        empty = dict(episodes=0, goals=0, gentle_goals=0, faults=0)
        rows = []
        for i in range(1, args.stop_after + 1):
            s = sampler.current(i)
            sampler.advance(i, empty, empty)
            rows.append(dict(iteration=i, seed=args.seed + s.layout, toys=s.toys,
                             mixed_variant="B", plan_action=True, curriculum="mixed", teacher_sha256="a",
                             num_envs=2048, batch_envs=64, rollout=128, valid_samples=2048*128, student_updates=1,
                             teacher_only=dict(faults=0), student_only=dict(faults=0),
                             sync_read=True, fused_tof=True, teacher_graph=True, physics_replays_this_iter=640,
                             teacher_graph_replays_this_iter=125, label_graph_replays_this_iter=125,
                             device_sample_used_mib=12000, device_update_used_mib=15000, torch_reserved_peak_mib=16200,
                             steps_per_second=1 if s.layout_steps==0 else 35500, sample_s=5., update_s=2.))
        result = distill_pair.summarize(rows, "B", 2048, 64, "a", 18900)
        self.assertEqual((result["steps_per_second"], result["peak_mib"]), (35500, 18900))
        rows[-1]["teacher_graph_replays_this_iter"] = 0
        with self.assertRaises(RuntimeError):
            distill_pair.summarize(rows, "B", 2048, 64, "a", 18900)

    def test_tune_honors_partner_and_rejects_oom(self):
        def probe(i, lanes, batch):
            a = dict(peak_mib=14300, steps_per_second=39000)
            if lanes > 2048:
                return [a, dict(failed="oom")]
            return [a, dict(peak_mib=19000 if batch == 64 else 20700, steps_per_second=35000)]
        with contextlib.redirect_stdout(io.StringIO()):
            chosen, trials = distill_pair.tune(20480, probe)
        self.assertEqual((chosen["num_envs"], chosen["batch_envs"]), (2048, 64))
        self.assertEqual(chosen["steps_per_second"], 35000)
        self.assertGreater(len(trials), 1)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
            distill_pair.tune(10000, probe)

    def test_two_physical_cards_one_teacher_and_valid_resume_commands(self):
        import json
        from pathlib import Path
        import shlex
        import tempfile
        from unittest.mock import patch

        def gpu(i):
            return dict(index=i, uuid=f"GPU-{i}", total_mib=24564, free_mib=24000)

        def probe(args, variant, card, trial, lanes, batch):
            self.assertEqual(card["index"], 3 if variant == "A" else 5)
            return dict(peak_mib=19910, steps_per_second=32000 if batch == 64 else 33000)

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            teacher = root / "my teacher.pt"
            teacher.write_bytes(b"test")
            out = root / "new pair"
            with patch.object(distill_pair, "gpu_info", gpu), patch.object(distill_pair, "run_probe", probe), \
                    contextlib.redirect_stdout(io.StringIO()):
                distill_pair.main(["--autotune", "--gpus", "3", "5", "--toy-root", name, "--teacher", str(teacher),
                                   "--teacher-iteration", "22408", "--out", str(out)])
            manifest = json.loads((out / "sizing.json").read_text())
            self.assertEqual(manifest["chosen"]["num_envs"], 2048)
            for variant in "AB":
                cmd = shlex.split(manifest["commands"][variant])
                options = distill.options(["--toy-root", name, "--fresh-mix", "--fast-distill",
                                           *cmd[cmd.index("fresh")+1:]])
                self.assertEqual(options.variant, variant)
                self.assertEqual(options.teacher_sha256, distill.digest(teacher))
                self.assertEqual(options.out, out / variant)
                self.assertFalse(options.out.exists())
                options.out.mkdir()
                (options.out / "latest.pt").touch()
                (options.out / "frozen_teacher.pt").touch()
                resume = shlex.split(manifest["resume"][variant])
                restart = distill.options(["--toy-root", name, *resume[resume.index("resume")+1:]])
                for key in ("seed", "num_envs", "steps", "batch_envs", "layout_iters", "teacher_only_iters",
                            "anneal_iters", "preset", "until", "out"):
                    self.assertEqual(getattr(options, key), getattr(restart, key))
                self.assertEqual(restart.teacher, [options.out / "frozen_teacher.pt"])

    def test_fixed_size_single_launch_surviving_peer_and_single_recovery(self):
        import json
        import os
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from . import distill_recover

        def gpu(i):
            return dict(index=i, uuid=f"GPU-{os.getpid()}-{i}", total_mib=24564, free_mib=24000)

        with tempfile.TemporaryDirectory() as name, patch.object(distill_pair, "gpu_info", side_effect=gpu) as cards, \
                contextlib.redirect_stdout(io.StringIO()) as stdout, contextlib.redirect_stderr(io.StringIO()):
            root = Path(name)
            script = root / "distill.sh"
            script.write_text('echo "$1-$CUDA_VISIBLE_DEVICES"\nif [[ $3 == A ]]; then exit 7; fi\nsleep 0.1\necho done\n')
            out = root / "out"
            argv = ["--start", "--toy-root", name, "--out", str(out), "--gpus", "3", "5"]
            fresh = argv + ["--teacher", str(script), "--teacher-iteration", "22408"]
            with self.assertRaisesRegex(RuntimeError, "exit=7"):
                distill_pair.main(fresh)
            manifest = json.loads((out / "sizing.json").read_text())
            self.assertEqual(manifest["chosen"], dict(num_envs=2048, batch_envs=64))
            self.assertEqual(manifest["trials"], [])
            self.assertEqual((out / "A.log").read_text().splitlines(), ["fresh-" + gpu(3)["uuid"]])
            self.assertEqual((out / "B.log").read_text().splitlines(), ["fresh-" + gpu(5)["uuid"], "done"])
            self.assertIn("A GPU 3 PID", stdout.getvalue())
            self.assertIn("B GPU 5 PID", stdout.getvalue())
            with self.assertRaises(SystemExit):
                distill_pair.main(fresh)
            cards.reset_mock()
            with patch.object(distill_recover, "recover_commands", return_value={"B": ["bash", str(script), "resume"]}) as get:
                distill_pair.main(["--recover", "--only", "B", *argv])
                get.assert_called_once_with(root, out, ["B"], None, num_envs=None)
            cards.assert_called_once_with(5)
            log, = out.glob("B.resume-*.log")
            self.assertEqual(log.read_text().splitlines(), ["resume-" + gpu(5)["uuid"], "done"])
            self.assertEqual((out / "B.log").read_text().splitlines(), ["fresh-" + gpu(5)["uuid"], "done"])

    def test_busy_card_and_stale_progress(self):
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        with patch.object(distill_pair.subprocess, "check_output", side_effect=["GPU-test, 24564, 21234\n", "284\n"]):
            with self.assertRaisesRegex(RuntimeError, "284"):
                distill_pair.gpu_info(3)
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            (folder / "progress.json").write_text('{"pid": 31, "live_iteration": 19}')
            self.assertIsNone(distill_pair._progress(folder, 29))
            self.assertIn("completed=19", distill_pair._progress(folder, 31))
