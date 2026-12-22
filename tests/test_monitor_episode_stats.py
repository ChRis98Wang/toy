"""Check in-worker aggregation, sample coverage and read limits."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from toy_monitor import episode_stats
from toy_monitor.episode_stats import episode_line
from toy_monitor.service import ssh_program
from toy_monitor.tb import _tb_values
from toy_monitor.worker import sample


class EpisodeStatsTest(unittest.TestCase):
    def test_distinct_denominators_for_dense_course_diagnostics(self):
        def report(gentle, events, force, both, fall, outside, timeout):
            counts = dict(gentle=gentle, events_only=events, force_only=force,
                          both=both, fall=fall, outside=outside, timeout=timeout,
                          target_blocked=0)
            return episode_line([dict(_episodes=counts, episodes_completed=sum(counts.values()))])

        fresh = report(847, 102, 406, 467, 0, 138, 227)
        transfer = report(440, 62, 240, 472, 3, 75, 825)
        self.assertIn("峰力超限 873/975（89.5%）", fresh)
        self.assertIn("未到达中超时 825/903（91.4%）", transfer)
        self.assertIn("全部匹配回合超时率 39.0%", transfer)
        clean = report(8, 0, 0, 0, 0, 0, 0)
        self.assertNotIn("未到达中超时", clean)
        self.assertNotIn("峰力超限", clean)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.metrics = self.root / "metrics.jsonl"
        self.episodes = self.root / "episodes.jsonl"
        self.settings = dict(root=str(self.root), gpu=False, tail=50)
        self.base = dict(iteration=21, seed=2012, toys=24)
        self.metric = dict(self.base, continue_on_contact=True, episodes_completed=1)
        self.goal = dict(
            self.base,
            reason="goal",
            goal=True,
            toy_events=2,
            peak_toy_force_n=60.0,
            rollout_step=3,
            env_id=7,
            toy_ids=["private-id"],
        )

    def write(self, path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def rows(self):
        return sample(self.settings)["runs"][0]["rows"]

    def test_disjoint_bins_and_boundaries_do_not_leak_raw_data(self):
        self.write(
            self.metrics,
            [dict(self.metric, episodes_completed=8, episode_goal_rate=0.5)],
        )
        cases = [
            self.goal,
            dict(self.goal, toy_events=3),
            dict(self.goal, peak_toy_force_n=60.1),
            dict(self.goal, toy_events=3, peak_toy_force_n=60.1),
        ]
        cases += [
            dict(self.goal, reason=reason, goal=False)
            for reason in ("fall", "outside", "timeout", "target_blocked")
        ]
        self.write(self.episodes, [dict(row, env_id=i) for i, row in enumerate(cases)])
        rows = self.rows()
        self.assertEqual(
            rows[0]["_episodes"],
            dict(
                gentle=1,
                events_only=1,
                force_only=1,
                both=1,
                fall=1,
                outside=1,
                timeout=1,
                target_blocked=1,
            ),
        )
        self.assertEqual(
            list(_tb_values(rows[0])),
            list(
                _tb_values(
                    dict(self.metric, episodes_completed=8, episode_goal_rate=0.5)
                )
            ),
        )
        self.assertNotIn("private-id", json.dumps(rows))
        self.assertNotIn("env_id", json.dumps(rows))
        self.assertNotIn("优先", episode_line(rows))
        self.assertIn("未到达 4", episode_line(rows))
        self.assertIn("逐回合匹配 8/8", episode_line(rows))
        remote = json.loads(
            subprocess.check_output(
                [sys.executable, "-"], text=True, input=ssh_program(self.settings)
            )
        )
        self.assertEqual(remote["runs"][0]["rows"], rows)

    def test_require_matched_identity_complete_unique_rows_and_valid_data(self):
        for case in (
            dict(self.goal, toys=8),
            dict(self.goal, seed=7),
            dict(self.goal, iteration=20),
            dict(self.goal, reason="unexpected"),
            dict(self.goal, peak_toy_force_n=float("nan")),
            dict(self.goal, toy_events=-1),
            dict(self.goal, goal=False),
        ):
            with self.subTest(mismatch=case):
                self.write(self.episodes, [case])
                self.write(self.metrics, [self.metric])
                self.assertEqual(episode_line(self.rows()), "")
        self.write(self.metrics, [dict(self.metric, episodes_completed=2)])
        for rows in ([self.goal], [self.goal, self.goal]):
            self.write(self.episodes, rows)
            self.assertEqual(episode_line(self.rows()), "")
        self.write(self.metrics, [dict(self.metric, episode_goal_rate=0.0)])
        self.assertEqual(episode_line(self.rows()), "")
        self.write(self.episodes, [self.goal])
        self.assertEqual(episode_line(self.rows()), "")

    def test_tail_limits_partial_lines_and_no_unnecessary_reads(self):
        self.write(self.metrics, [self.metric, dict(self.metric, iteration=22)])
        self.assertEqual(episode_line(self.rows()), "")
        self.episodes.symlink_to(self.metrics)
        self.assertEqual(episode_line(self.rows()), "")
        self.episodes.unlink()
        self.write(self.episodes, [self.goal, dict(self.goal, iteration=22)])
        with patch.object(episode_stats, "_EPISODE_LINES", 1):
            self.assertIn("逐回合匹配 1/2", episode_line(self.rows()))
        with patch.object(episode_stats, "_EPISODE_BYTES", 15):
            self.assertEqual(episode_line(self.rows()), "")
        with self.episodes.open("ab") as stream:
            stream.write(
                b"BAD\n"
                + b"x" * 70000
                + b"\n"
                + json.dumps(dict(self.goal, iteration=22)).encode()
            )
        run = sample(self.settings)["runs"][0]
        self.assertIn("逐回合匹配 2/2", episode_line(run["rows"]))
        with patch.object(
            episode_stats,
            "_open",
            side_effect=AssertionError("unexpected episodes read"),
        ):
            self.settings["cursors"] = {run["path"]: run["cursor"]}
            self.assertEqual(self.rows(), [])
            self.write(
                self.metrics,
                [dict(self.metric, continue_on_contact=False, strict_episodes=3)],
            )
            self.assertEqual(episode_line(self.rows()), "")

    def test_only_last_50_eligible_rollouts_can_drive_a_suggestion(self):
        self.write(self.metrics, [dict(self.metric, episodes_completed=100)])
        self.write(
            self.episodes, [dict(self.goal, env_id=i, toy_events=3) for i in range(100)]
        )
        rows = self.rows()
        text = episode_line(rows)
        self.assertIn("仅次数超限 100", text)
        self.assertIn("优先检查重复触碰", text)
        self.assertEqual(episode_line(rows + [{}] * 50), "")


if __name__ == "__main__":
    unittest.main()
