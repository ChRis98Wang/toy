"""Offline probe checks. No live GPU or remote shell required."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from toy_monitor import probe


class ProbeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.run_dir = self.root / "toy-one" / "runs" / "trot"
        self.run_dir.mkdir(parents=True)
        self.log = self.run_dir / "metrics.jsonl"
        self.config = {"root": str(self.root), "gpu": False, "tail": 2}

    def poll(self, **kwargs):
        (run,) = probe.collect(dict(self.config, **kwargs))["runs"]
        self.config["cursors"] = {run["path"]: json.loads(json.dumps(run["cursor"]))}
        return run

    def test_tail_then_append_incomplete_and_bad_lines(self):
        self.log.write_bytes(b'{"iteration":1}\n{"iteration":2}\n{"iteration":3}\n{"iter')
        run = self.poll()
        self.assertTrue(run["reset"])
        self.assertEqual([r["iteration"] for r in run["rows"]], [2, 3])
        self.assertFalse(self.poll()["reset"])
        self.assertFalse(self.poll()["rows"])
        with self.log.open("ab") as stream:
            stream.write(b'ation":4}\nBAD\n{"iteration":5}\n{"iteration":6}\n')
        run = self.poll()
        self.assertFalse(run["reset"])
        self.assertEqual([r["iteration"] for r in run["rows"]], [4, 5, 6])
        self.assertIn("1", run["warning"])
        self.assertFalse(self.poll()["rows"])

    def test_replaced_truncated_and_rewritten_same_inode(self):
        self.log.write_text('{"iteration":1}\n')
        self.poll()
        for method, step in (("rewrite", 2), ("rotate", 3), ("truncate", None)):
            with self.subTest(method=method):
                if method == "rotate":
                    self.log.rename(self.log.with_suffix(".old"))
                expected = [{"iteration": step}] if step else []
                self.log.write_text(json.dumps(expected[0]) + "\n" if expected else "")
                run = self.poll()
                self.assertTrue(run["reset"])
                self.assertEqual(run["rows"], expected)

    def test_progress_events_and_empty_metrics_priority(self):
        index = self.run_dir / "progress.json"
        index.write_text(
            json.dumps(
                dict(
                    status="finished",
                    start=1,
                    parts=[dict(through=123)],
                    record={"env": {"SECRET": "private"}},
                )
            )
        )
        progress = self.poll()["progress"]
        self.assertEqual(progress, dict(status="finished", start=1, through=123, error=""))
        event_file = self.run_dir / "events.out.tfevents.1"
        event_file.touch()
        self.assertTrue(self.poll()["events"])
        self.assertFalse(self.poll()["reset"])
        self.log.touch()
        index.write_text("{")
        run = self.poll()
        self.assertFalse(run["events"])
        self.assertTrue(run["reset"])
        self.assertIn("progress.json", run["warning"])

    def test_limits_glob_and_symlinks(self):
        self.log.touch()
        os.utime(self.log, (1, 1))
        second = self.root / "toy-two" / "runs"
        second.mkdir(parents=True)
        (second / "metrics.jsonl").touch()
        for name in (".git", "checkpoints", ".hidden"):
            (second / name).mkdir()
            (second / name / "metrics.jsonl").touch()
        (second / "linked").symlink_to(self.run_dir, target_is_directory=True)
        (second / "unrelated").mkdir()
        (second / "unrelated" / "metrics.jsonl").symlink_to(self.log)
        pattern = str(self.root / "toy-*" / "runs")
        snapshot = probe.collect(dict(self.config, root=pattern))
        self.assertEqual([r["path"] for r in snapshot["runs"]], [str(second), str(self.run_dir)])
        self.assertEqual(self.poll(root=pattern, depth=0)["path"], str(second))
        self.assertEqual(self.poll(root=pattern, limit=1)["path"], str(second))
        self.assertFalse(probe.collect(dict(self.config, root=str(second / "linked")))["runs"])

    def test_subprocess_and_metrics_filter(self):
        self.log.write_text(
            '{"iteration":1,"training_phase":"fixed_scan","actor_graph":"replay",'
            '"steps_per_s":345,"peak":NaN,"error_rate":null,"per_foot":[[1,2],[3,4]],'
            '"cmd":"--out /private","env":{"token":"hidden"}}\n'
        )
        script = Path(probe.__file__).read_text()
        raw = subprocess.check_output([sys.executable, "-", json.dumps(self.config)], input=script, text=True)
        (run,) = json.loads(raw)["runs"]
        self.assertIn("非有限数值", run["warning"])
        self.assertEqual(
            run["rows"],
            [
                dict(
                    iteration=1,
                    training_phase="fixed_scan",
                    actor_graph="replay",
                    steps_per_s=345,
                    error_rate=None,
                    per_foot=[[1, 2], [3, 4]],
                )
            ],
        )

    def test_distill_remote_scores_are_bounded_and_windows_survive_tail(self):
        from toy_monitor.service import ssh_program

        rows = [
            dict(iteration=i, toys=4, level=0, next_toys=8 if decision == "promote" else 4,
                 task="toys-distill", curriculum="progressive", profile="paper",
                 course_window=2048, course_required_streak=2, teacher_iteration=26638,
                 teacher_only=dict(episodes=12, goals=10, clean_goals=9, faults=0),
                 course_decision=decision, window_episodes=2048, window_goal_rate=.85,
                 window_gentle_rate=.68, teacher_probability=0, joint_mae_rad=.02,
                 student_only=dict(episodes=5, goals=4, gentle_goals=3, goal_rate=.8,
                                   faults=0, mean_peak_n=None, outside=float("nan"), token="private",
                                   hidden=123, falls=[1, 2], timeouts={"secret": True}))
            for i, decision in enumerate(("hold", "pass", "promote", "complete", "collect"), 1)
        ]
        self.log.write_text("".join(json.dumps(row) + "\n" for row in rows))
        (self.run_dir / "latest.pt").write_text("not a checkpoint")
        script = ssh_program(dict(self.config, tail=1))
        raw = subprocess.check_output([sys.executable, "-"], input=script, text=True)
        (run,) = json.loads(raw)["runs"]
        self.assertIsNone(run["progress"]["through"])
        self.assertIn("非有限数值", run["warning"])
        self.assertNotIn("private", raw)
        (row,) = run["rows"]
        self.assertEqual(row["task"], "toys-distill")
        self.assertEqual(row["curriculum"], "progressive")
        self.assertEqual(row["profile"], "paper")
        self.assertEqual(row["teacher_only"]["goals"], 10)
        self.assertEqual(row["course_decision"], "collect")
        self.assertEqual(row["student_only"], dict(episodes=5, goals=4, gentle_goals=3,
                                                    faults=0, goal_rate=.8, mean_peak_n=None))
        self.assertNotIn("goals", row)
        self.assertEqual([r["course_decision"] for r in run["decisions"]],
                         ["hold", "pass", "promote", "complete"])
        self.assertEqual(run["decisions"][2]["next_toys"], 8)
        self.assertEqual(run["decisions"][2]["window_gentle_rate"], .68)
        self.assertEqual(run["decisions"][2]["course_required_streak"], 2)
        self.assertNotIn("student_only", run["decisions"][2])
        self.assertNotIn("teacher_only", run["decisions"][2])

    def test_distill_resume_matches_only_training_module(self):
        saved = self.run_dir / "latest.pt"
        saved.touch()
        modules = b"python\0-m\0forget_me_not.t1.distill\0"
        resume = b"--resume=" + os.fsencode(saved)
        with patch.object(Path, "read_bytes", return_value=modules + resume):
            self.assertEqual(probe._out_dir(os.getpid()), str(self.run_dir))
        for argv in (b"python\0-m\0other\0" + resume,
                     modules + resume + b"\0--out=" + os.fsencode(self.root),
                     modules + b"--select-teacher\0--out=" + os.fsencode(self.run_dir),
                     modules + b"--eval-teacher\0--out=" + os.fsencode(self.run_dir)):
            with patch.object(Path, "read_bytes", return_value=argv):
                self.assertIsNone(probe._out_dir(os.getpid()))

    def test_device_matching_uses_process_cwd_and_physical_gpu(self):
        self.log.touch()
        code = "import time; print('ready',flush=True); time.sleep(30)"
        argv = [sys.executable, "-c", code, "--out", "runs/trot"]
        other_dir = self.root / "toy-two" / "runs" / "trot"
        other_dir.mkdir(parents=True)
        with (
            subprocess.Popen(argv, cwd=self.root / "toy-one", stdout=subprocess.PIPE) as p,
            subprocess.Popen(argv[:-2] + ["--log-dir=" + str(other_dir)], stdout=subprocess.PIPE) as other,
        ):
            try:
                self.assertEqual(p.stdout.readline(), b"ready\n")
                self.assertEqual(other.stdout.readline(), b"ready\n")
                data = [
                    [
                        ["3", "GPU-a", "RTX 4090", "54", "9110", "24564", "67"],
                        ["5", "GPU-b", "RTX 4090", "[N/A]", "1234", "24564", "55"],
                    ],
                    [
                        ["GPU-a", str(p.pid)],
                        ["GPU-b", str(p.pid)],
                        ["GPU-b", str(other.pid)],
                    ],
                ]
                with patch.object(probe, "_smi", side_effect=data):
                    result = probe.collect(dict(self.config, gpu=True))
                self.assertEqual(result["runs"][0]["gpu_ids"], [3, 5])
                self.assertEqual(result["runs"][0]["pids"], [p.pid])
                self.assertIsNone(result["gpus"][1]["util"])
                self.assertEqual(result["gpus"][0]["memory_used"], 9110)
                self.assertNotEqual(result["gpus"][0]["device_id"], result["gpus"][1]["device_id"])
                self.assertNotIn("GPU-a", json.dumps(result))
                self.assertEqual(probe._out_dir(other.pid), str(other_dir))
            finally:
                p.terminate()
                other.terminate()

    def test_multiple_output_flags_must_agree(self):
        argv = b"python\0--out\0" + os.fsencode(self.run_dir) + b"\0"
        with patch.object(Path, "read_bytes", return_value=argv + b"--out=" + os.fsencode(self.root)):
            self.assertIsNone(probe._out_dir(os.getpid()))
        with patch.object(
            Path,
            "read_bytes",
            return_value=argv + b"--log-dir=" + os.fsencode(self.run_dir),
        ):
            self.assertEqual(probe._out_dir(os.getpid()), str(self.run_dir))

    def test_unavailable_gpu_does_not_hide_tasks(self):
        self.log.write_text('{"iteration":101}\n')
        with patch.object(probe, "_smi", side_effect=FileNotFoundError):
            result = probe.collect(dict(self.config, gpu=True))
        self.assertTrue(result["warnings"])
        self.assertEqual(result["runs"][0]["rows"], [{"iteration": 101}])
        self.assertEqual(result["runs"][0]["gpu_ids"], [])


if __name__ == "__main__":
    unittest.main()
