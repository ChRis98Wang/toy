"""Course windows outside the chart tail. No GPU or SSH server required."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from toy_monitor import probe
from toy_monitor.__main__ import options
from toy_monitor.service import Source, ssh_program


def sample(step, decision="collect", **extra):
    return dict(
        iteration=step,
        toys=32,
        seed=step // 40 + 2000,
        event_weight=3.75,
        risk_feedback="on",
        reward_profile="stable-progress",
        block_episodes=42,
        block_goal_rate=0.75,
        block_decision=decision,
        **extra,
    )


class WindowCacheTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.log = Path(folder.name) / "metrics.jsonl"
        self.settings = dict(root=folder.name, gpu=False, tail=2)
        args, _ = options(["--tail", "2"])
        self.source = Source(dict(root=folder.name, gpu=False, name="monitor"), args)

    def write(self, *rows, mode="w"):
        with self.log.open(mode) as log:
            for row in rows:
                print(json.dumps(row), file=log)

    def poll(self):
        self.source.poll()
        host, group = self.source.public
        self.assertTrue(host["online"], host.get("warnings"))
        card, rows, _ = group[0]
        return card["_decisions"], card["latest"], [r["iteration"] for r in rows]

    def test_first_read_finds_older_decisions_without_exposing_unrelated_fields(self):
        # More than one 64 KiB chunk. The normal chart should still contain just two points.
        self.write(
            *(
                sample(
                    i,
                    "hold" if i % 40 == 0 else "collect",
                    error="private",
                    source="sensitive",
                    unused=1000,
                    extra="x" * 1000,
                )
                for i in range(1, 450)
            )
        )
        with patch.object(probe, "_row", wraps=probe._row) as parse:
            history, latest, series = self.poll()
        self.assertLess(parse.call_count, 20)
        self.assertEqual(series, [448, 449])
        self.assertEqual(latest["risk_feedback"], "on")
        self.assertEqual(latest["event_weight"], 3.75)
        self.assertEqual([r["iteration"] for r in history], list(range(160, 441, 40)))
        self.assertEqual(history[-1]["block_goal_rate"], 0.75)
        self.assertTrue(
            all(
                set(r).isdisjoint({"source", "error", "extra", "unused"})
                for r in history
            )
        )
        self.assertEqual(self.poll()[0], history)
        ssh = subprocess.check_output(
            [sys.executable, "-"], input=ssh_program(self.settings), text=True
        )
        self.assertEqual(json.loads(ssh)["runs"][0]["decisions"], history)

    def test_repoll_increment_and_replacement(self):
        self.write(sample(1, "hold"), sample(2), sample(3))
        first = self.poll()[0]
        self.write(
            sample(4, "promote", block_next_toys=48), sample(5), sample(6), mode="a"
        )
        self.assertEqual([r["iteration"] for r in self.poll()[0]], [1, 4])
        self.assertEqual(
            [r["iteration"] for r in first], [1]
        )  # No mutation of published cards.
        self.write(sample(4, "hold"), sample(3, "hold"), mode="a")
        current = self.poll()[0]
        self.assertEqual([r["iteration"] for r in current], [1, 3, 4])
        self.assertEqual(current[-1]["block_decision"], "hold")
        self.assertNotIn("block_next_toys", current[-1])
        self.write(sample(4), mode="a")
        self.assertEqual([r["iteration"] for r in self.poll()[0]], [1, 3])
        self.write(sample(1))
        self.assertEqual(self.poll()[0], [])
        self.log.rename(self.log.with_suffix(".old"))
        self.write(
            dict(
                iteration=2,
                strict_decision="demote",
                strict_next_toys=32,
                strict_episodes=4096,
                strict_window=4096,
                strict_successes=100,
                strict_demotion_reason="low_goal",
                toy_risk="expected",
            ),
            sample(3),
            sample(4),
        )
        (strict,) = self.poll()[0]
        self.assertEqual(strict["strict_successes"], 100)
        self.assertEqual(strict["strict_demotion_reason"], "low_goal")
        self.assertEqual(strict["toy_risk"], "expected")

    def test_bounded_scan_and_partial_write(self):
        self.write(sample(1, "hold"), *(sample(i) for i in range(2, 1001)))
        with patch.object(probe, "_MAX_BYTES", 8192):
            self.assertEqual(self.poll()[0], [])
        with self.log.open("a") as f:
            f.write(json.dumps(sample(1001, "promote")))
        self.assertEqual(self.poll()[0], [])
        with self.log.open("a") as f:
            f.write("\n")
        self.assertEqual([r["iteration"] for r in self.poll()[0]], [1001])
        self.assertEqual([r["iteration"] for r in self.poll()[0]], [1001])


if __name__ == "__main__":
    unittest.main()
