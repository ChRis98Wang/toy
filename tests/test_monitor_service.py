"""No hardware, cloud access or simulation required."""

import contextlib
import http.client
import importlib.util
import io
import json
import os
import subprocess
import sys
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from toy_monitor.__main__ import handler, options, report_text
from toy_monitor.service import Source, ssh_program, view
from toy_monitor.tb import Mirror, read_events


class ServiceTest(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.folder = self.root / "run A"
        self.folder.mkdir()
        self.log = self.folder / "metrics.jsonl"
        self.log.write_text('{"iteration":1,"reward":1,"steps":5120,"elapsed_s":2,"per_foot":[1,2,3,4]}\n')
        self.progress = self.folder / "progress.json"
        self.progress.write_text('{"status":"running","parts":[{"through":1}]}')
        self.a, _ = options(["--tail", "3"])
        self.spec = dict(name="machine", root=str(self.root), gpu=False, gpu_map={"run *": 3})
        self.src = Source(self.spec, self.a)

    def snapshot(self, sources=None, metric=""):
        return view(sources or [self.src], self.a, metric)

    def test_local_poll_and_marker_handling(self):
        self.src.poll()
        first = self.snapshot()["runs"][0]
        self.assertEqual(first["gpu"], [3])
        self.assertEqual(first["via"], "手动")
        self.assertEqual(first["state"], "live")
        self.assertEqual(first["sps"], 2560)
        self.assertEqual(self.snapshot(metric="per_foot/RL")["runs"][0]["series"], [[1, 3]])
        with self.log.open("a") as f:
            f.write('{"iteration":2,"reward":2}\n{"iteration":3')
        self.src.poll()
        self.assertEqual(self.snapshot()["runs"][0]["series"], [[1, 1], [2, 2]])
        with self.log.open("a") as f:
            f.write(',"reward":3}\n{"iteration":4,"reward":4}\n')
        self.src.poll()
        r = self.snapshot()["runs"][0]
        self.assertEqual(r["series"], [[2, 2], [3, 3], [4, 4]])
        self.assertEqual(r["saved"], 1)
        old = time.time() - 700
        for file in (self.log, self.progress):
            os.utime(file, (old, old))
        self.src.poll()
        self.assertEqual(self.snapshot()["runs"][0]["state"], "stale")
        self.progress.write_text('{"status":"finished","parts":[{"through":4}]}')
        self.src.poll()
        self.assertEqual(self.snapshot()["runs"][0]["state"], "finished")

    def test_parallel_hosts_same_run_offline_recovery(self):
        self.src.poll()
        remote = Source(dict(self.spec, host="test", name="remote"), self.a)

        def call(spec, cfg, timeout):
            return json.loads(
                subprocess.check_output([sys.executable, "-"], input=ssh_program(cfg), text=True)
            )

        with patch("toy_monitor.service.remote", call):
            remote.poll()
        state = self.snapshot([self.src, remote])
        self.assertEqual(len(state["runs"]), 2)
        self.assertEqual(len({r["id"] for r in state["runs"]}), 2)
        self.assertEqual(state["runs"][0]["series"], state["runs"][1]["series"])
        with (
            patch("toy_monitor.service.remote", side_effect=ConnectionError("test")),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            remote.poll()
        state = self.snapshot([self.src, remote])
        self.assertEqual([r["state"] for r in state["runs"]], ["live", "offline"])
        self.assertIn("离线", report_text(state))
        self.assertEqual(state["runs"][1]["latest"]["iteration"], 1)
        with patch("toy_monitor.service.remote", call):
            remote.poll()
        self.assertEqual(self.snapshot([remote])["runs"][0]["state"], "live")

    def test_bad_addresses_and_host_header(self):
        for bad in ["-F", "login\ncommand", "a;ls"]:
            with self.assertRaises(ValueError):
                Source(dict(self.spec, host=bad), self.a)
        self.src.poll()
        with ThreadingHTTPServer(("127.0.0.1", 0), handler(lambda k: self.snapshot(metric=k))) as web:
            threading.Thread(target=web.serve_forever, daemon=True).start()
            try:
                conn = http.client.HTTPConnection(*web.server_address, timeout=5)
                for path, status, headers in [
                    ("/", 200, {}),
                    ("/api/state", 200, {}),
                    ("/api/state", 403, {"Host": "not-local"}),
                    ("/api/state", 403, {"Sec-Fetch-Site": "cross-site"}),
                    ("/../../etc/passwd", 404, {}),
                    ("/summary.txt", 200, {}),
                ]:
                    conn.request("GET", path, headers=headers)
                    r = conn.getresponse()
                    self.assertEqual(r.status, status)
                    text = r.read()
                    if status == 200 and path == "/api/state":
                        self.assertEqual(json.loads(text)["runs"][0]["latest"]["iteration"], 1)
                conn.close()
            finally:
                web.shutdown()

    @unittest.skipUnless(importlib.util.find_spec("tensorboard"), "tensorboard not installed")
    def test_live_mirror_native_events_and_ssh_combination(self):
        root = self.root / "native"
        mirror = Mirror(root)
        self.addCleanup(mirror.close)
        self.a.tb_dir = root
        s = Source(self.spec, self.a, mirror)
        s.poll()
        self.assertTrue(s.public[0]["online"])
        key = self.snapshot([s])["runs"][0]["mirror"]
        reader = Source(dict(self.spec, root=str(root)), options([])[0])
        reader.poll()
        self.assertEqual(self.snapshot([reader])["runs"][0]["series"], [[1, 1]])
        with self.log.open("a") as f:
            f.write('{"iteration":2,"reward":2}\n')
        s.poll()
        s.poll()
        self.assertEqual(len(self.snapshot([s])["runs"]), 1)
        reader.poll()
        reader.poll()
        self.assertEqual(self.snapshot([reader])["runs"][0]["series"], [[1, 1], [2, 2]])
        self.assertEqual([x["iteration"] for x in read_events(root / key, 5)], [1, 2])
        packet = json.loads(
            subprocess.check_output(
                [sys.executable, "-"], input=ssh_program(dict(root=str(root), gpu=False, tail=3)), text=True
            )
        )
        self.assertEqual(packet["runs"][0]["rows"][-1]["reward"], 2)


if __name__ == "__main__":
    unittest.main()
