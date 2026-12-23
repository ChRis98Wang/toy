"""Regression coverage for single-writer runs and live vs durable progress."""
import errno
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .distill import _progress, _resume_tail, _training_lock


class ProgressTest(unittest.TestCase):
    def test_live_is_not_saved_and_errors_keep_last_step(self):
        with TemporaryDirectory() as name:
            out = Path(name)
            values = dict(live_iteration=23, active_iteration=24, layout=1, toys=48)
            _progress(out, 21, 21, "running", phase="layout", **values)
            first = json.loads((out / "progress.json").read_text())
            self.assertEqual(first["through"], 21)
            self.assertEqual(first["pid"], os.getpid())
            self.assertEqual(first["phase"], "layout")
            _progress(out, 21, 21, "error", RuntimeError("failure"), **values)
            last = json.loads((out / "progress.json").read_text())
            self.assertEqual(last["error"], "RuntimeError")
            self.assertEqual(last["phase"], "error")
            self.assertGreaterEqual(last["updated_at"], first["updated_at"])
            for key, value in values.items():
                self.assertEqual(last[key], value)

    def test_empty_directory_lock(self):
        with TemporaryDirectory() as name:
            out = Path(name) / "A"
            out.mkdir()
            for fallback in (False, True):
                with self.subTest(fallback=fallback):
                    if fallback:
                        stub = patch("fcntl.flock", side_effect=OSError(errno.ENOTSUP, "no locks"))
                        stub.start()
                        self.addCleanup(stub.stop)
                    with self.assertRaisesRegex(ValueError, "stop"):
                        with _training_lock(out):
                            self.assertFalse(any(out.iterdir()))
                            with self.assertRaises(RuntimeError):
                                with _training_lock(out):
                                    self.fail("second writer")
                            raise ValueError("stop")
                    with _training_lock(out):
                        self.assertFalse(any(out.iterdir()))

    def test_resume_only_quarantines_an_unfinished_tail(self):
        prefix = b'{"iteration":1}\n{"iteration":2}\n'
        for tail in (b"", b'{"iteration":3}', b'{"iteration":', b'{"text":"\xe6', b"{" + b"a"*70000):
            with self.subTest(n=len(tail)), TemporaryDirectory() as name:
                path = Path(name) / "metrics.jsonl"
                path.write_bytes(prefix + tail)
                _resume_tail(path)
                _resume_tail(path)
                backups = list(path.parent.glob("*.partial-*"))
                if tail and not tail.endswith(b"}"):
                    self.assertEqual([p.read_bytes() for p in backups], [tail])
                    self.assertEqual(path.read_bytes(), prefix)
                else:
                    self.assertFalse(backups)
                    self.assertEqual(path.read_bytes(), prefix + tail + (b"\n" if tail else b""))
