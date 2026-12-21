"""Exercise the same path as the all-machine brief and the selected-step dialog."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from toy_monitor.__main__ import main, options, report_text
from toy_monitor.service import Source, feedback_at, view


class BriefTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.args, _ = options(["--tail", "2"])
        self.src = Source(
            {
                "name": "host",
                "root": str(self.root),
                "gpu": False,
                "gpu_map": {"/private/archive": 2},
            },
            self.args,
        )

    def log(self, name, rows, done=False):
        path = self.root / name
        path.mkdir()
        (path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        if done:
            (path / "progress.json").write_text('{"status":"finished"}')
        return path

    def test_default_report_limits_to_current_and_matches_exact_rollouts(self):
        base = dict(
            toys=64,
            seed=1001,
            block_decision="collect",
            contact_course="progressive",
            block_required_gentle_rate=0.40,
            block_goal_rate=0.706,
            block_episodes=2050,
            block_gentle_goal_rate=0.11,
            block_mean_peak_force_n=172,
            block_mean_peak_limit_n=160,
            block_mean_toy_events=3,
            block_mean_events_limit=2.5,
        )
        rows = [
            dict(base, iteration=10, block_decision="hold"),
            dict(
                base,
                iteration=11,
                episodes_completed=2,
                episode_goal_rate=0.5,
                risk_feedback="shadow",
            ),
            dict(base, iteration=12, block_decision="demote", block_next_toys=48),
        ]
        folder = self.log("active", rows)
        self.log("history", [dict(iteration=1, reward=200)], True)
        ep = dict(seed=1001, toys=64, iteration=11)
        episodes = [
            dict(ep, goal=True, reason="goal", toy_events=1, peak_toy_force_n=123),
            dict(ep, goal=False, reason="outside"),
        ]
        (folder / "episodes.jsonl").write_text(
            "".join(json.dumps(e) + "\n" for e in episodes)
        )
        self.src.poll()
        state = view([self.src], self.args)
        text = report_text(state)
        self.assertIn("active", text)
        self.assertNotIn("history", text)
        self.assertNotIn("private", text)
        self.assertIn(
            "history", report_text(view([self.src], self.args, scope="history"))
        )
        run = next(r for r in state["runs"] if r["active"])
        self.assertNotIn("_decisions", json.dumps(state))
        record = feedback_at([self.src], run["id"], 11)
        self.assertNotIn("_episodes", record["latest"])
        for value in (
            "29.00个百分点",
            "0.5次",
            "12N",
            "仅峰值力超限 1",
            "出界 1",
            "shadow",
            "#10",
        ):
            self.assertIn(value, record["feedback"])
        self.assertNotIn("#12", record["feedback"])
        self.assertNotIn("降级→48", record["feedback"])

    def test_zero_labels_do_not_show_perfect_prediction(self):
        self.log(
            "run",
            [
                dict(iteration=4, fpm_xy_error_m=0, fpm_updates=0),
                dict(
                    iteration=5,
                    field_landings=0,
                    field_target_error_cm=0,
                    fpm_label_share=0,
                    fpm_xy_error_m=0,
                    field_precise_rate=0,
                ),
            ],
        )
        self.src.poll()
        r = view([self.src], self.args, scope="active")["runs"][0]
        self.assertEqual(r["curves"]["fpm_xy_error_m"], [[4, None], [5, None]])
        self.assertIsNone(r["latest"]["field_target_error_cm"])
        self.assertIsNone(r["latest"]["field_precise_rate"])
        self.assertNotIn("FPM误差 0", r["feedback"])
        self.assertIsNone(
            feedback_at([self.src], r["id"], 4)["latest"]["fpm_xy_error_m"]
        )

    def test_cli_uses_recorded_counts_and_strict_target(self):
        self.log(
            "current",
            [
                dict(
                    iteration=200,
                    strict_episodes=3852,
                    strict_window=4096,
                    strict_successes=2743,
                    strict_success_rate=2743 / 3852,
                    real_toy_rate=0.00048,
                    predicted_toy_rate=0.00033,
                    route_cross_track_m=0.09,
                    waypoint_hit_count=2,
                    waypoint_switches=4,
                )
            ],
        )
        self.log("archived", [dict(iteration=2, reward=0)], True)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["--local", str(self.root), "--brief"])
        self.assertEqual(code, 0)
        for item in (
            "current",
            "剩余全失败仍达标",
            "单步碰撞终止",
            "0.048%/0.033%",
            "横向偏差 9cm",
            "2/4",
        ):
            self.assertIn(item, out.getvalue())
        self.assertNotIn("archived", out.getvalue())
