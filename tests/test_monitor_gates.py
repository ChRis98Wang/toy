"""Curriculum diagnostics need no trainer imports, device or live runs."""

import json
import math
import unittest

from toy_monitor.gates import gates


def strict(**changes):
    row = dict(
        iteration=18385,
        seed=2019,
        toys=32,
        strict_decision="collect",
        strict_episodes=3852,
        strict_window=4096,
        strict_successes=2742,
        strict_pending=21,
        strict_streak=0,
    )
    return dict(row, **changes)


def contact(**changes):
    row = dict(
        iteration=12854,
        seed=2005,
        toys=8,
        contact_course="progressive",
        block_episodes=6549,
        block_elapsed_s=339.2,
        block_min_seconds=600,
        block_decision="collect",
        block_goal_rate=0.638,
        block_gentle_goal_rate=0.129,
        block_required_gentle_rate=0.25,
        block_mean_toy_events=2.65,
        block_mean_peak_force_n=176.9,
        block_mean_events_limit=2.0,
        block_mean_peak_limit_n=160,
        block_gate_result="goal_rate",
    )
    return dict(row, **changes)


class GateTest(unittest.TestCase):
    def test_unfinished_strict_window_can_guarantee_one_vote(self):
        result = gates({}, [strict(strict_streak=1)])
        self.assertIs(result["strict"], True)
        self.assertEqual(result["threshold"], 0.65)
        self.assertEqual(result["remaining"], "待244回合")
        self.assertEqual(result["progress"], 3852 / 4096)
        self.assertEqual(result["streak"], 1)
        self.assertEqual(result["trail"], "")
        for phrase in ("2663/4096", "剩余全失败仍达标", "未结算", "已过1/2窗"):
            self.assertIn(phrase, result["gate"])
        self.assertNotIn("升级→", result["gate"])

    def test_strict_round_up_boundary_unreachable_and_bounds(self):
        exact = strict(strict_successes=2663)
        self.assertIn("全失败仍达标", gates({}, [exact])["gate"])
        self.assertIn("需再成功1次", gates({}, [strict(strict_successes=2662)])["gate"])
        self.assertIn(
            "全成功仍差1次", gates({}, [strict(strict_successes=2418)])["gate"]
        )
        self.assertIn(
            "需再成功244次", gates({}, [strict(strict_successes=2419)])["gate"]
        )
        rate_only = strict(strict_rate_min=0.66, strict_rate_max=0.72)
        del rate_only["strict_successes"]
        self.assertIn("全失败仍达标", gates({}, [rate_only])["gate"])
        self.assertIn(
            "最高仅60.00%",
            gates({}, [dict(rate_only, strict_rate_min=0.55, strict_rate_max=0.6)])[
                "gate"
            ],
        )

    def test_strict_resolution_includes_only_earlier_same_toys_as_reference(self):
        old = strict(
            iteration=18000,
            strict_successes=2480,
            strict_decision="hold",
            strict_episodes=4096,
        )
        closed = strict(
            strict_episodes=4096, strict_decision="promote", strict_next_toys=64
        )
        result = gates({"_decisions": [old, closed]}, [closed])
        self.assertEqual(result["previous"], 2480 / 4096)
        self.assertEqual(result["progress"], 1.0)
        self.assertEqual(result["remaining"], "已结算")
        self.assertIn("升级→64玩具", result["gate"])
        self.assertIn("严格66.9%", result["trail"])
        self.assertNotIn("全失败", result["gate"])

    def test_contact_shows_all_deficits_not_just_first_gate(self):
        result = gates({}, [contact()])
        self.assertIs(result["strict"], False)
        self.assertEqual(result["threshold"], 0.25)
        self.assertEqual(result["remaining"], "还差261秒")
        self.assertAlmostEqual(result["progress"], 339.2 / 600)
        self.assertIsNone(result["streak"])
        for part in (
            "到达距65%差1.20",
            "轻碰距25%差12.10",
            "2次",
            "0.65次",
            "160N",
            "16.9N",
        ):
            self.assertIn(part, result["gate"])
        self.assertNotIn("\n", result["gate"])

    def test_shortcut_bypasses_impact_checks_but_retains_goal_check(self):
        before = contact(block_gentle_goal_rate=0.50)
        after = dict(before, block_gate_result="pass", block_goal_rate=0.65)
        for row in (before, after):
            result = gates({}, [row])
            self.assertIn("轻碰≥50%", result["gate"])
            self.assertNotIn("超", result["gate"])
        self.assertIn("到达距65%", gates({}, [before])["gate"])
        self.assertNotIn("到达距65%", gates({}, [after])["gate"])

    def test_progress_uses_both_constraints_and_no_synthetic_gate(self):
        empty = contact(
            block_episodes=0, block_elapsed_s=599.8, block_required_gentle_rate=None
        )
        result = gates({}, [empty])
        self.assertEqual(result["progress"], 0)
        self.assertEqual(result["remaining"], "还差1秒，待32回合")
        self.assertIsNone(result["threshold"])
        self.assertNotIn("25%", result["gate"])
        partial = dict(
            empty,
            block_episodes=16,
            block_elapsed_s=602,
            block_gate_result="gentle_rate",
        )
        self.assertEqual(gates({}, [partial])["progress"], 0.5)
        self.assertEqual(gates({}, [partial])["remaining"], "待16回合")
        self.assertNotIn("25%", gates({}, [partial])["gate"])

    def test_historical_view_merges_and_limits_trail_by_selected_iteration(self):
        cache = [
            contact(
                iteration=i,
                block_decision="hold",
                seed=2000 + i,
                block_gentle_goal_rate=0.1 * i,
            )
            for i in range(1, 8)
        ]
        # Include an unrelated earlier strict decision and a later decision at the same density.
        cache += [
            strict(
                iteration=99, toys=8, strict_decision="promote", strict_episodes=4096
            )
        ]
        card = {"_decisions": cache}
        changed = dict(cache[3], block_gentle_goal_rate=0.23, block_demote_guard=True)
        different = contact(
            iteration=5, toys=16, block_decision="demote", block_next_toys=8
        )
        result = gates(card, [changed, different, contact(iteration=6)])
        self.assertEqual(result["previous"], 0.23)
        self.assertEqual(result["trail"].count("#"), 3)
        for part in ("#3", "#4 种子2004 8玩具", "6549回合", "轻碰23.0%", "降级→8玩具"):
            self.assertIn(part, result["trail"])
        for step in (1, 2, 6, 7, 99):
            self.assertNotIn(f"#{step}", result["trail"])
        self.assertIn("降级保护中", gates(card, [changed])["gate"])
        self.assertIsNone(gates(card, [contact(iteration=2, toys=16)])["previous"])

    def test_missing_data_and_warmup(self):
        self.assertIn("预热", gates({}, [strict(strict_decision="warmup")])["gate"])
        self.assertEqual(gates({}, [])["gate"], "")
        self.assertEqual(gates({}, [{"iteration": 1, "reward": 0.1}])["gate"], "")
        bad = contact(
            block_required_gentle_rate=math.nan,
            block_elapsed_s=math.inf,
            block_mean_toy_events=math.inf,
            block_streak=["private"],
        )
        result = gates({}, [bad])
        self.assertIsNone(result["threshold"])
        self.assertIsNone(result["progress"])
        self.assertIsNone(result["streak"])
        self.assertNotIn("private", json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    unittest.main()
