"""Read-only GPU assignment checks using simulated hosts and process evidence."""

import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from toy_monitor.__main__ import main, options, report_text
from toy_monitor.service import Source, check_problems, view


def task(path, gpus=(), age=0, status="running", pid=104):
    return {
        "path": path,
        "gpu_ids": list(gpus),
        "pids": [pid] if gpus and pid else [],
        "mtime": time.time() - age,
        "progress": {"status": status},
        "rows": [{"iteration": 5, "reward": 2}],
        "events": False,
    }


def packet(runs):
    return {
        "time": time.time(),
        "runs": runs,
        "gpus": [{"id": gpu} for gpu in (0, 1, 3, 5)],
    }


class AllocationTest(unittest.TestCase):
    def setUp(self):
        self.args, _ = options([])

    def source(self, mapping, runs, name="box", host="box"):
        source = Source({"name": name, "host": host, "root": "/logs", "gpu_map": mapping}, self.args)
        source.ingest(packet(runs))
        return source

    def snapshot(self, plan, *runs):
        return view([self.source(plan, list(runs))], self.args)

    def test_labels_are_exact_and_never_change_binding_patterns(self):
        source = Source(
            dict(
                name="box",
                root="/logs",
                gpu_map={"run": 1},
                task_names={"/logs/run": "Cat ④"},
            ),
            self.args,
        )
        source.ingest(packet([task("/logs/run", [1])]))
        snapshot = view([source], self.args)
        self.assertEqual(snapshot["runs"][0]["name"], "Cat ④")
        self.assertEqual(snapshot["runs"][0]["path"], "/logs/run")
        self.assertFalse(check_problems(snapshot, True))
        source.spec["gpu_map"] = {"Cat ④": 1}
        self.assertTrue(check_problems(view([source], self.args), True))
        for bad in ({"run": "alias"}, {"/logs/run": 3}, {"/logs/run": "\n"}):
            with self.assertRaises(ValueError):
                Source(dict(name="box", root="/logs", task_names=bad), self.args)

    def test_plan_is_not_evidence_and_observed_wins(self):
        for plan, devices, status in (
            ({}, [], "unknown"),
            ({}, [1], "detected"),
            ({"run": 1}, [], "manual"),
            ({"run": 1}, [1], "verified"),
            ({"run": 3}, [1], "mismatch"),
            ({"run": 1, "/logs/run": 3}, [1], "ambiguous"),
            ({"run": [3, 1]}, [1, 3], "verified"),
            ({"run": 3}, [1, 3], "mismatch"),
            ({"run": [1, 3]}, [1], "mismatch"),
        ):
            with self.subTest(status=status, plan=plan, devices=devices):
                snapshot = self.snapshot(plan, task("/logs/run", devices))
                run = snapshot["runs"][0]
                self.assertEqual(run["allocation"]["status"], status)
                self.assertEqual(run["allocation"]["observed"], devices)
                self.assertEqual(run["gpu"], devices or ([1] if plan else []))
                self.assertEqual(
                    bool(check_problems(snapshot)),
                    status not in ("detected", "verified"),
                )
                self.assertEqual(bool(check_problems(snapshot, True)), status != "verified")
                self.assertIn(run["allocation"]["message"], report_text(snapshot))

    def test_missing_pid_never_verifies_or_reuses_previous_observation(self):
        src = self.source({"run": 1}, [task("/logs/run", [1])])
        checked = view([src], self.args)
        self.assertFalse(check_problems(checked, True))
        src.ingest(packet([task("/logs/run", [1], pid=None)]))
        for _ in range(2):
            snapshot = view([src], self.args)
            run = snapshot["runs"][0]
            self.assertEqual(run["via"], "手动")
            self.assertEqual(run["gpu"], [1])
            self.assertEqual(run["allocation"]["observed"], [])
            self.assertTrue(check_problems(snapshot))
        self.assertFalse(check_problems(checked, True))

    def test_distinct_hosts_can_reuse_gpu_number_and_name(self):
        sources = [
            self.source({"run": 1}, [task("/logs/run", [1])], name=host, host=host)
            for host in ("box-a", "box-b")
        ]
        self.assertFalse(check_problems(view(sources, self.args), True))
        sources.append(self.source({"cat": 1}, [task("/logs/cat", [1], pid=123)], name="C", host="box-a"))
        snapshot = view(sources, self.args)
        self.assertFalse(check_problems(snapshot))
        self.assertIn("共用 GPU 1", check_problems(snapshot, True)[0])

    def test_two_aliases_of_one_device_cannot_pass_strict_check(self):
        sources = []
        for i, alias in enumerate(("first", "second")):
            logs = [task("/logs/run", [i])]
            src = self.source({"run": i}, logs, name=alias, host=alias)
            data = packet(logs)
            data["gpus"][i]["device_id"] = "same-hardware"
            src.ingest(data)
            sources.append(src)
        snapshot = view(sources, self.args)
        self.assertFalse(check_problems(snapshot))
        self.assertIn("共用 GPU", check_problems(snapshot, True)[0])

    def test_no_live_task_in_source_or_expected_path(self):
        for runs in [
            [],
            [task("/logs/run", [1], age=400)],
            [task("/logs/run", status="finished")],
            [task("/logs/run", status="error")],
        ]:
            with self.subTest(runs=runs):
                src = self.source({"run": 1}, runs + [task("/logs/other", [3])])
                snapshot = view([src], self.args)
                self.assertTrue(snapshot["hosts"][0]["checks"])
                self.assertTrue(check_problems(snapshot))
                self.assertTrue(check_problems(self.snapshot({}, *runs)))

    def test_pattern_must_match_one_live_directory(self):
        one = task("/logs/trot-one", [1])
        old = task("/logs/trot-before", status="finished")
        two = task("/logs/trot-two", [3], pid=105)
        self.assertFalse(check_problems(self.snapshot({"trot-*": 1}, old, one), True))
        broad = self.snapshot({"trot-*": 1}, one, two)
        self.assertIn("2 个活跃", broad["hosts"][0]["checks"][0])
        self.assertTrue(all(c["allocation"]["status"] == "ambiguous" for c in broad["runs"]))
        self.assertTrue(check_problems(broad))
        precise = self.snapshot({one["path"]: 1, two["path"]: 3}, old, one, two)
        self.assertFalse(check_problems(precise, True))
        absent = self.snapshot({"trot-*": 2}, one)
        self.assertIn("卡号不可见", absent["hosts"][0]["checks"][0])

    def test_cached_offline_process_is_not_current(self):
        src = self.source({"run": 1}, [task("/logs/run", [1])])
        with (
            patch("toy_monitor.service.remote", side_effect=ConnectionError("offline")),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            src.poll()
        snapshot = view([src], self.args)
        card = snapshot["runs"][0]
        self.assertEqual(card["allocation"]["status"], "unknown")
        self.assertEqual(card["allocation"]["observed"], [])
        self.assertFalse(card["pids"])
        self.assertTrue(check_problems(snapshot))

    def test_cli_check_and_configuration_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = Path(directory) / "config.json"
            config = {"name": "test", "root": "/logs"}
            command = ["--config", str(cfg), "--check"]
            for mapping, extra, code in (
                ({"run": 1}, ["--require-plan"], 0),
                ({"run": 3}, [], 1),
                ({}, [], 0),
                ({}, ["--require-plan"], 1),
            ):
                cfg.write_text(json.dumps({"sources": [dict(config, gpu_map=mapping)]}))
                with (
                    patch(
                        "toy_monitor.service.sample",
                        return_value=packet([task("/logs/run", [1])]),
                    ),
                    contextlib.redirect_stdout(io.StringIO()) as stdout,
                ):
                    self.assertEqual(main(command + extra), code)
                    self.assertEqual(bool(json.loads(stdout.getvalue())["checks"]), bool(code))
            cfg.write_text('{"sources":[{"name":"x","root":"/","gpu_map":{"run":3,"run":1}}]}')
            for args in (
                command,
                ["--check", "--demo"],
                ["--require-plan"],
                ["--check", "--tb-dir", "tb"],
            ):
                with (
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as caught,
                ):
                    options(args)
                self.assertEqual(caught.exception.code, 2)
        for bad in (-1, False, [True], [1, 1], [[], 3], [], "1", None):
            with self.assertRaises(ValueError):
                self.source({"run": bad}, [])


if __name__ == "__main__":
    unittest.main()
