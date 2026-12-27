"""Full export is independent of the live dashboard's limits and cursors."""
import gzip
import http.client
import json
import os
import subprocess
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from toy_monitor.__main__ import handler, options
from toy_monitor.demo import examples
from toy_monitor.service import Source, export_all, ssh_program, view


class ExportAllTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.args, _ = options([])
        self.spec = dict(name="local", root=str(self.root), gpu=False)

    def add(self, name, archived=False):
        folder = self.root / name
        folder.mkdir(parents=True)
        log = folder / "metrics.jsonl"
        log.write_text('{"iteration":1,"reward":3}\n')
        if archived:
            progress = folder / "progress.json"
            progress.write_text('{"status":"finished","parts":[{"through":1}]}')
            for file in (log, progress):
                os.utime(file, (1, 1))
        return log

    def test_unlimited_export_reuses_cache_but_never_advances_it_or_mirrors(self):
        live = self.add("live")
        for i in range(35):
            self.add(f"archive-{i}", archived=True)
        self.args.tb_dir = self.root / "mirror"
        self.add("mirror/skip")
        self.add(".hidden/skip")
        (self.root / "linked").symlink_to(live.parent, target_is_directory=True)
        src = Source(self.spec, self.args)
        src.poll()
        published = src.public
        cursors = src.cursors
        self.assertEqual(len(published[1]), 30)
        src.mirror = Mock()
        with live.open("a") as f:
            f.write('{"iteration":2,"reward":4}\n{"iteration":3')
        with patch("toy_monitor.service._series", side_effect=AssertionError("read chart")):
            state = export_all([src], self.args)
        self.assertEqual((state["active_count"], state["history_count"]), (1, 35))
        self.assertEqual(len({r["id"] for r in state["runs"]}), 36)
        self.assertEqual(state["hosts"][0]["warnings"], [])
        for r in state["runs"]:
            self.assertTrue(r["feedback"])
            self.assertEqual((r["series"], r["curves"]), ([], {}))
            self.assertEqual(r["result_row"]["日志轮次"], 2 if r["active"] else 1)
            self.assertNotIn("path", r)
            self.assertNotIn("pids", r)
        self.assertIs(src.public, published)
        self.assertIs(src.cursors, cursors)
        self.assertEqual(src.args.limit, 30)
        src.mirror.append.assert_not_called()
        self.assertEqual(view([src], self.args, scope="active")["runs"][0]["latest"]["iteration"], 1)
        src.poll()
        self.assertEqual(view([src], self.args, scope="active")["runs"][0]["latest"]["iteration"], 2)
        self.assertEqual(len(src.public[1]), 30)
        src.mirror.append.assert_called_once()

    def test_ssh_and_local_same_basename_and_offline_fallback(self):
        self.args.limit = 1
        self.add("live")
        self.add("old", archived=True)
        src = Source(self.spec, self.args)
        other = Source(dict(self.spec, name="remote", host="train"), self.args)

        def remote(spec, cfg, timeout):
            return json.loads(subprocess.check_output(
                [sys.executable, "-"], input=ssh_program(cfg), text=True,
            ))

        with patch("toy_monitor.service.remote", remote):
            other.poll()
            state = export_all([src, other], self.args)
        self.assertEqual(len({r["id"] for r in state["runs"]}), 4)
        with patch("toy_monitor.service.remote", side_effect=ConnectionError("offline")):
            state = export_all([src, other], self.args)
        self.assertTrue(state["hosts"][0]["online"])
        self.assertFalse(state["hosts"][1]["online"])
        self.assertIn("缓存", state["hosts"][1]["warnings"][0])
        self.assertEqual(len(state["runs"]), 3)
        cached = next(r for r in state["runs"] if r["host"] == "remote")
        self.assertEqual(cached["state"], "offline")
        self.assertFalse(cached["active"])
        self.assertTrue(cached["feedback"])
        self.assertTrue(other.public[0]["online"])

    def test_demo_http_no_parameters_no_scan_and_no_duplicate_ids(self):
        args, _ = options(["--demo", "--tail", "4"])
        sources = examples(args)
        host, group = sources[0].public
        sources[0].public = host, group + group[:1]
        callback = Mock(side_effect=lambda: export_all(sources, args))
        app = handler(Mock(), get_export=callback)
        with (
            patch.object(Source, "poll", side_effect=AssertionError("demo polled")),
            ThreadingHTTPServer(("127.0.0.1", 0), app) as web,
        ):
            threading.Thread(target=web.serve_forever, daemon=True).start()
            conn = http.client.HTTPConnection(*web.server_address, timeout=5)
            try:
                for path, headers, expected in (
                    ("/api/export-all?root=/tmp", {}, 400),
                    ("/api/export-all?scope=active", {}, 400),
                    ("/api/export-all", {"Sec-Fetch-Site": "cross-site"}, 403),
                ):
                    conn.request("GET", path, headers=headers)
                    res = conn.getresponse()
                    self.assertEqual(res.status, expected)
                    res.read()
                callback.assert_not_called()
                conn.request("GET", "/api/export-all", headers={"Accept-Encoding": "gzip"})
                res = conn.getresponse()
                self.assertEqual(res.status, 200)
                self.assertEqual(res.getheader("Cache-Control"), "no-store")
                self.assertEqual(res.getheader("Content-Encoding"), "gzip")
                state = json.loads(gzip.decompress(res.read()))
                self.assertTrue(state["demo"])
                self.assertEqual(len(state["hosts"]), 3)
                self.assertEqual((state["active_count"], state["history_count"]), (5, 2))
                self.assertEqual(len(state["runs"]), 7)
                callback.assert_called_once_with()
            finally:
                conn.close()
                web.shutdown()
