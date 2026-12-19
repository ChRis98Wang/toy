"""Regression tests for reward-feedback text exported by the monitor."""

import unittest

from toy_monitor.feedback import feedback_text


class FeedbackTest(unittest.TestCase):
    def test_latest_block_does_not_average_counters(self):
        card = {
            "name": "Toy-risk-2",
            "host": "4004",
            "allocation": {"observed": [0, 2], "expected": [4]},
            "state": "live",
            "saved": 9,
        }
        rows = [
            {"iteration": 8, "block_episodes": 40, "block_goal_rate": 0.9, "block_decision": "hold"},
            {"iteration": 9, "block_episodes": 2, "block_goal_rate": 0.5},
            {
                "iteration": 10,
                "block_episodes": 20,
                "block_goal_rate": 0.8,
                "block_clean_goal_rate": 0.3,
                "block_gentle_goal_rate": 0.45,
                "block_mean_toy_events": 4.2,
                "block_mean_peak_force_n": 126.5,
                "block_gate_result": "mean_events",
                "block_decision": "collect",
            },
        ]
        out = feedback_text(card, rows)
        for s in (
            "4004 · GPU 0,2 · Toy-risk-2",
            "日志 #10 · 保存 #9",
            "20 回合",
            "到达 80.00%",
            "无碰撞到达 30.00%",
            "轻碰达标 45.00%",
            "事件/回合 4.2",
            "平均峰力N 126.5",
            "事件数超限",
            "上一结算窗 #8",
            "90.00%",
        ):
            self.assertIn(s, out)
        self.assertNotIn("50.00%", out)
        self.assertNotIn("严格到达", out)

    def test_no_samples_is_not_zero_success(self):
        out = feedback_text(
            {"state": "finished"},
            [
                {
                    "iteration": 12,
                    "seed": 42,
                    "toys": 8,
                    "strict_episodes": 10,
                    "strict_success_rate": 0.9,
                    "strict_window": 10,
                    "strict_decision": "promote",
                    "strict_next_toys": 16,
                },
                {"iteration": 13, "seed": 43, "toys": 16, "strict_episodes": 0, "strict_success_rate": 0},
            ],
        )
        for s in (
            "历史 · 完成",
            "当前窗 无完整回合",
            "最近非空窗 #12 玩具 8 种子 42",
            "10/10 回合",
            "严格到达 90.00%",
            "最近调档 #12 升级，玩具 8→16",
        ):
            self.assertIn(s, out)
        self.assertNotIn("严格到达 0", out)
        self.assertNotIn("无碰撞到达", out)

    def test_trends_reset_at_layout_phase_or_config_change(self):
        rows = [
            {
                "iteration": i,
                "reward": -2 if i < 25 else 4,
                "actor_graph": "capture_failed",
                "steps": 20480,
                "elapsed_s": 2,
                "net_forward_mps": 0.21,
                "spread_cost": 0.14,
                "stall_rate": 0.075,
            }
            for i in range(50)
        ]
        out = feedback_text({}, rows)
        for s in (
            "本轮分项 · 外张代价 0.14",
            "总 -2→4",
            "步/s 10240→10240",
            "外张 0.14",
            "净速m/s 0.21",
            "停滞 7.50%",
            "CUDA Graph 已回退",
        ):
            self.assertIn(s, out)
        for key in ("seed", "toys", "training_phase", "num_envs", "contact_course", "reward_profile"):
            with self.subTest(key=key):
                changed = rows[:-1] + [dict(rows[-1], **{key: 7})]
                out = feedback_text({}, changed)
                self.assertIn("近1条中位数", out)
                self.assertNotIn("→", out)

    def test_selected_iteration_and_older_settled_window(self):
        rows = [{"iteration": i, "strict_episodes": i, "strict_decision": "collect"} for i in range(1, 80)]
        rows[0].update(strict_decision="hold", strict_success_rate=0.75)
        rows[-1].update(
            reward=2.451648881234, net_forward_mps=0.1632, field_target_error_cm=2.35, wm_loss=0.0134
        )
        out = feedback_text({"state": "history", "selected_iteration": 79}, rows)
        self.assertIn("本轮 · 奖励 2.451648881234，净速m/s 0.1632，落点偏差cm 2.35，WM损失 0.0134", out)
        self.assertIn("历史 · 指定轮次", out)
        self.assertIn("日志 #79", out)
        self.assertIn("上一结算窗 #1", out)
        rows[5]["toys"] = 20
        self.assertNotIn("上一结算窗", feedback_text({}, rows))

    def test_feet_and_native_tensorboard(self):
        row = {
            "Train/mean_reward": -1.2,
            "Perf/total_fps": 8400,
            "Train/mean_episode_length": 77,
            "completed_steps_per_foot": [0, 2, 28, 72],
            "Toy/Gait/swing_unloaded_per_foot/FR": 0.25,
        }
        out = feedback_text({}, [row])
        for s in (
            "总 -1.2",
            "步/s 8400",
            "回合长度 77",
            "FL/FR/RL/RR",
            "完成步数 0/2/28/72",
            "摆动卸载 —/25.00%/—/—",
        ):
            self.assertIn(s, out)

    def test_no_raw_text_or_invalid_values(self):
        card = {
            "name": "/secret/location",
            "host": "user@machine",
            "path": "/user",
            "gpu": [99],
            "pids": [1234],
            "summary": "MyPrivateKey",
            "alerts": ["api_key"],
            "allocation": {"expected": [99]},
        }
        row = {
            "block_episodes": 8,
            "block_goal_rate": 2,
            "block_mean_toy_events": [1],
            "wm_loss": float("inf"),
            "reward": float("nan"),
            "training_phase": "secret",
            "reward_profile": "ghp_private",
            "source": "MyPrivateKey",
        }
        out = feedback_text(card, [row])
        for s in (
            "secret",
            "user",
            "99",
            "1234",
            "MyPrivateKey",
            "api_key",
            "ghp_private",
            "200.00%",
            "nan",
            "inf",
        ):
            self.assertNotIn(s, out)
        self.assertIn("GPU 未核实", out)
        self.assertIn("到达 —", out)
        self.assertIn("暂无训练记录", feedback_text(card, []))
