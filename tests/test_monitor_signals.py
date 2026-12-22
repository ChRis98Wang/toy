"""Diagnostic exports must reflect actual samples, not missing or repeated metrics."""

import unittest

from toy_monitor.signals import signals


class SignalTests(unittest.TestCase):
    def test_conditioned_hit_score_excludes_steps_without_any_contact(self):
        inactive = dict(hard_hit_weight=0, hard_risk_samples=100, hard_hit_rate=.1)
        empty = dict(hard_hit_weight=1, hard_risk_samples=0, hard_risk_cond_brier=0, hard_hit_rate=0.)
        active = dict(hard_hit_weight=1, hard_risk_samples=8, hard_risk_cond_brier=.22,
                      hard_hit_rate=.002, predicted_hard_hit_rate=.004, hard_hit_cost=.002)
        self.assertNotIn("条件Brier", "".join(signals([empty])))
        out = "".join(signals([inactive, empty, active]))
        self.assertIn("峰力>60N控制步 0.100%", out)
        self.assertIn("重碰预测率 0.400%", out)
        self.assertIn("有接触时条件Brier 0.22", out)
        self.assertIn("接触样本 8", out)

    def test_landings_use_pooled_denominators_only_where_known(self):
        rows = [
            dict(field_landings=0, field_target_error_cm=0, field_precise_rate=0),
            dict(
                field_landings=90,
                field_target_error_cm=10,
                field_precise_rate=0.6,
                field_toy_rate=0.05,
            ),
            dict(field_landings=10, field_target_error_cm=2, field_precise_rate=0.1),
        ]
        out = "".join(signals(rows))
        self.assertIn("场内落足 100", out)
        self.assertIn("5cm精准 55.00%", out)
        self.assertIn("踩玩具 5.00%(90次)", out)
        self.assertIn("有效目标误差中位 6cm", out)
        self.assertNotIn("精准", "".join(signals(rows[:1])))

    def test_only_latest_contiguous_rows_and_never_cumulative_counters(self):
        rows = [
            dict(iteration=i, seed=42, falls=2, block_episodes=100 * i)
            for i in range(60)
        ]
        out = "".join(signals(rows))
        self.assertIn("同场近50轮", out)
        self.assertIn("跌倒 100", out)
        self.assertNotIn("6000", out)
        for change in (
            dict(seed=43),
            dict(toys=16),
            dict(training_phase="model_warmup"),
            dict(risk_feedback="shadow"),
            dict(event_weight=3.75),
            dict(block_decision="hold"),
        ):
            with self.subTest(change=change):
                out = "".join(signals([dict(rows[0], **change), *rows[1:4]]))
                self.assertIn("近3轮", out)
                self.assertIn("跌倒 6", out)

    def test_risk_heads_compare_matching_labels_and_include_rare_wheel_collisions(self):
        rows = [
            dict(
                real_toy_rate=0.1,
                predicted_toy_rate=0.2,
                steps=10,
                wheel_stumble_rate=[0.0, 0.0],
            ),
            dict(
                real_toy_rate=0.0,
                predicted_toy_rate=0.0,
                steps=90,
                wheel_stumble_rate=[0.0, 0.03],
            ),
            dict(real_toy_rate=1.0, steps=2, wheel_stumble_rate=[0.0, 0.0]),
        ]
        out = "".join(signals(rows))
        self.assertIn("实测/预测均值 1.000%/2.000%", out)
        self.assertIn("RL/RR绊轮率均值 0.000%/1.000%", out)
        self.assertNotIn("预测", "".join(signals(rows[-1:])))

    def test_foot_vectors_model_labels_and_cost_terms(self):
        rows = [
            dict(
                steps=10,
                completed_steps_per_foot=[4, 0, 7, 2],
                fpm_updates=0,
                fpm_xy_error_m=0,
                net_forward_mps=0.2,
                stall_rate=0.5,
                field_landings=8,
                progress_reward=2,
            ),
            dict(
                completed_steps_per_foot=[4, 0, 0, 1],
                fpm_updates=1,
                fpm_xy_error_m=0.02,
                toy_collision_cost=0.15,
                imagined_contact_risk_cost=0,
                front_width_p95_cm=34.0,
            ),
        ]
        out = signals(rows)
        self.assertEqual(len(out), 5)
        text = "".join(out)
        for entry in (
            "净速 0.2m/s",
            "停滞 50.0%",
            "FL/FR/RL/RR 完成步 8/0/7/3",
            "FPM误差 2cm",
            "前进奖励 2",
            "碰撞代价 0.15",
            "想象风险扣分 0",
        ):
            self.assertIn(entry, text)
        self.assertNotIn("FPM误差", "".join(signals(rows[:1])))
        self.assertIn("前宽P95 34cm", "".join(signals(rows, detailed=True)))

    def test_missing_values_tensorboard_and_untrusted_text(self):
        self.assertEqual(signals([]), [])
        self.assertEqual(
            signals(
                [
                    dict(
                        steps=0,
                        wm_loss=float("inf"),
                        reward=float("nan"),
                        falls=True,
                        stall_rate=2,
                        name="/private",
                        toy_contact_steps="secret",
                    )
                ]
            ),
            [],
        )
        row = {
            "Toy/Gait/stance_loaded_per_foot/FR": 0.55,
            "Toy/Wheel/wheel_stumble_rate/RL": 0.01,
        }
        out = "".join(signals([row]))
        self.assertIn("支撑承重 —/55%/—/—", out)
        self.assertIn("RL/RR绊轮率均值 1.000%/—", out)
