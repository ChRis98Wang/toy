"""No simulator or TensorBoard dependency required."""

import json
import math
import unittest

from toy_monitor.insights import summarize


class TestMonitorInsights(unittest.TestCase):
    def test_no_data_and_tensorboard_only(self):
        result = summarize([])
        self.assertEqual(result["window"], {})
        self.assertEqual(result["graph"], "待确认")
        self.assertIsNone(result["sps"])
        result = summarize([{"iteration": 70, "reward": -2.5, "steps_per_s": 120}])
        self.assertEqual((result["phase"], result["course"]), ("—", "—"))
        self.assertIn("-2.5", result["summary"])
        self.assertEqual(result["sps"], 120)
        self.assertIsNone(result["seconds"])

    def test_tensorboard_reward_comparison(self):
        rows = [dict(iteration=i, reward=i - 10) for i in range(20)]
        self.assertIn("中位数 4.5，此前 10 条为 -5.5", summarize(rows)["summary"])
        rows[0]["toys"] = 4
        self.assertNotIn("中位数", summarize(rows)["summary"])

    def test_phase_boundaries_and_speed(self):
        rows = [
            dict(iteration=i, wm_only_iters=2, fpm_bootstrap=4, steps=100, elapsed_s=i) for i in range(1, 6)
        ]
        self.assertEqual(summarize(rows[:2])["phase"], "模型预热")
        rows[2]["steps_per_s"] = 120
        result = summarize(rows[:4])
        self.assertEqual(result["phase"], "固定中心")
        self.assertEqual(result["sps"], (120 + 25) / 2)
        self.assertEqual(result["seconds"], 3.5)
        self.assertEqual(summarize(rows)["phase"], "预测中心")
        self.assertEqual(summarize(rows)["sps"], 20)

    def test_progressive_empty_window_after_promotion(self):
        old = dict(
            iteration=379,
            seed=2000,
            toys=16,
            block_episodes=400,
            block_goal_rate=0.8,
            block_gentle_goal_rate=0.3,
            block_decision="promote",
            block_next_toys=24,
            contact_course="progressive",
            actor_ms=24.0,
            collect_ms=13.5,
            torch_peak_allocated_mib=1100,
        )
        new = dict(
            iteration=380,
            seed=2001,
            toys=24,
            block_episodes=0,
            block_decision="collect",
            block_goal_rate=None,
            contact_course="progressive",
            command_delay_ms=8,
        )
        self.assertIn("升级至 24", summarize([old])["summary"])
        result = summarize([old, new])
        self.assertEqual(result["course"], "渐进")
        self.assertNotIn("%", result["summary"])
        self.assertIn("尚无完整回合", result["summary"])
        self.assertEqual(result["window"]["seed"], 2000)
        self.assertEqual(result["window"]["toys"], 16)
        self.assertEqual(
            result["timings"],
            dict(iteration=379, actor_ms=24.0, collect_ms=13.5, torch_peak_allocated_mib=1100),
        )

    def test_current_gate_is_not_a_final_decision(self):
        row = dict(
            iteration=320,
            block_episodes=100,
            block_min_seconds=600,
            block_elapsed_s=562.1,
            block_goal_rate=0.95,
            block_gentle_goal_rate=0,
            block_gate_result="gentle_rate",
            block_decision="collect",
            contact_course="progressive",
        )
        self.assertIn("38 秒", summarize([row])["summary"])
        self.assertNotIn("不足", summarize([row])["summary"])
        row.update(block_decision="hold", block_elapsed_s=601)
        self.assertIn("轻碰达标率不足", summarize([row])["summary"])
        row.update(block_decision="collect", block_episodes=4)
        self.assertIn("28 个完整回合", summarize([row])["summary"])
        row.update(contact_course="classic")
        self.assertEqual(summarize([row])["course"], "接触")

    def test_strict_excludes_prior_contact_stats(self):
        rows = [
            dict(iteration=1, block_episodes=64, block_goal_rate=0.99),
            dict(iteration=2, strict_episodes=0, strict_window=128),
        ]
        self.assertEqual(summarize(rows)["window"], {})
        rows.append(
            dict(
                iteration=3,
                strict_episodes=63,
                strict_window=128,
                strict_success_rate=0,
                strict_decision="collect",
                strict_level=2,
                toys=16,
                seed=2000,
            )
        )
        result = summarize(rows)
        self.assertEqual(result["course"], "严格")
        self.assertIn("63/128", result["summary"])
        self.assertIn("严格到达 0.0%", result["summary"])
        self.assertNotIn("轻碰", result["summary"])
        self.assertEqual(result["window"]["strict_level"], 2)

    def test_demotion_requires_explicit_decision(self):
        row = dict(block_episodes=100, block_demotion_reason="high_impact", block_decision="hold")
        self.assertFalse(summarize([row])["alerts"])
        row.update(block_decision="demote", block_next_toys=8)
        result = summarize([row])
        self.assertIn("碰撞过重", result["alerts"][0])
        self.assertIn("降级至 8", result["summary"])

    def test_need_consecutive_replays_in_same_capture(self):
        first = dict(iteration=305, actor_graph="replay", graph_captures=1, graph_replays=1)
        second = dict(first, iteration=306, graph_replays=2)
        self.assertEqual(summarize([first, second])["graph"], "连续回放")
        for change in (dict(iteration=307), dict(graph_captures=2), dict(seed=2019), dict(graph_replays=1)):
            with self.subTest(change=change):
                self.assertNotEqual(summarize([first, dict(second, **change)])["graph"], "连续回放")
        self.assertEqual(summarize([{"actor_graph": "replay"}])["graph"], "待确认")
        result = summarize([{"actor_graph": "capture_failed"}])
        self.assertEqual(result["graph"], "已回退")
        self.assertIn("CUDA", result["alerts"][0])

    def test_slowdown_only_for_comparable_samples(self):
        rows = [dict(iteration=i, seed=7, steps_per_s=100 if i <= 25 else 65) for i in range(1, 51)]
        self.assertIn("下降 35%", summarize(rows)["alerts"][0])
        rows[-1]["seed"] = 8
        self.assertFalse(summarize(rows)["alerts"])
        self.assertFalse(summarize(rows[:-1])["alerts"])

    def test_invalid_numbers(self):
        result = summarize(
            [
                dict(
                    iteration=1,
                    block_episodes=10,
                    block_goal_rate=math.nan,
                    actor_ms=math.inf,
                    elapsed_s=0,
                    steps=20480,
                    steps_per_s=math.nan,
                )
            ]
        )
        json.dumps(result, allow_nan=False)
        self.assertIsNone(result["sps"])
        self.assertIn("非有限", result["alerts"][0])
        self.assertNotIn("%", result["summary"])


if __name__ == "__main__":
    unittest.main()
