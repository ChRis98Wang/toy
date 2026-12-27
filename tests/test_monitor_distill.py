"""Exercise FMN distillation from the on-disk logs to the exported diagnostics."""

import contextlib
import io
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from toy_monitor.__main__ import main, options
from toy_monitor.service import Source, feedback_at, view


def scores(n, goals, gentle, clean=0, events=0, peak=0):
    return dict(
        episodes=n, goals=goals, gentle_goals=gentle, clean_goals=clean,
        falls=0, timeouts=n-goals, outside=0, faults=0,
        goal_rate=goals/n if n else None, gentle_goal_rate=gentle/n if n else None,
        clean_goal_rate=clean/n if n else None, events_per_episode=events if n else None,
        mean_peak_n=peak if n else None,
    )


def old_row(step, **overrides):
    # The first FMN logs lack task labels, progress.json and window size.
    row = dict(
        iteration=step, seed=31517, toys=4, next_toys=4, level=0, next_level=0,
        teacher_probability=0., teacher_fraction=0., student_updates=8,
        student_only=scores(0, 0, 0), course_goal_min=.8, course_gentle_min=.65,
        course_streak=0, course_decision="collect", window_episodes=0, window_faults=0,
        window_goal_rate=None, window_gentle_rate=None, physics_replays_this_iter=160,
        sample_s=1., update_s=.5, steps=step * 8192, steps_per_second=5461,
        valid_samples=8192, joint_mae_rad=.05, joint_loss=.07, odometer_loss=.002,
    )
    return dict(row, **overrides)


_K_MODES = (
    ("full", "Mix K"), ("lite", "Mix K-Lite"), ("pure", "Mix K-Pure"),
    ("space", "Mix K-Space"), ("lead", "Mix K-Lead"), ("lead-space", "Mix K-Lead-Space"),
    ("memory", "Mix K-Memory"),
)


class DistillMonitorTest(unittest.TestCase):
    def test_batch_export_k_uses_weighted_greedy_counts_and_explicit_input_mode(self):
        common = dict(task="toys-distill", curriculum="mixed", mixed_variant="K", student_phase="joint",
                      teacher_fraction=0., imitation_scale=0., action_profile="spatial_actor",
                      risk_map_mode="anchored", field_rank="off", student_only=scores(100, 98, 97),
                      mix_i_ppo_goal_rate=.87, mix_i_ppo_episodes=100, ppo_reward=-.2, ppo_kl_stop=True,
                      dr_physics_full_share=.75, dr_vision_heavy_share=.7, teacher_path="/secret/path")
        self.log(dict(common, iteration=1, mix_i_greedy_episodes=2, mix_i_greedy_goals=2))
        self.assertEqual(self.card()["course"], "Mix K（未记录输入模式）")
        for step, (mode, name) in enumerate(_K_MODES):
            first = 2 * step + 2
            self.log(dict(common, iteration=first, k_inputs=mode, mix_i_greedy_episodes=1,
                          mix_i_greedy_goals=1, mix_i_greedy_gentle_goals=0, mix_i_greedy_mean_peak_n=70),
                     dict(common, iteration=first+1, k_inputs=mode, mix_i_greedy_episodes=9,
                          mix_i_greedy_goals=4, mix_i_greedy_gentle_goals=0, mix_i_greedy_mean_peak_n=170))
            card = self.card()
            row = card["result_row"]
            self.assertEqual(row["实验/课程"], name)
            self.assertEqual(row["K 输入"], mode)
            self.assertEqual(row["动作模式"], "spatial_actor")
            self.assertEqual(row["末轮全物理(%)"], 75)
            self.assertEqual(row["末轮强视觉(%)"], 70)
            self.assertEqual(row["末轮 PPO 探索到达率(%)"], 87)
            self.assertEqual(row["回合数"], 10)
            self.assertEqual(row["到达率(%)"], 50)
            self.assertEqual(row["平均峰力(N)"], 160)
            self.assertEqual(row["轻碰达标率(%)"], 0)
            self.assertIsNone(row["无碰撞到达率(%)"])
            self.assertEqual(row["末轮 PPO 触发 KL 早停"], 1)
            self.assertIn(name, card["feedback"])
            self.assertIn("因 KL 提前停止更新 · 是", card["feedback"])
            self.assertNotIn("secret", str(row))

    def test_k_scratch_warmup_uses_logged_targets_and_actual_learning_rate(self):
        common = dict(task="toys-distill", curriculum="mixed", mixed_variant="K", k_inputs="full",
                      student_phase="joint", mixed_phase="warmup", learning_rate=.00003,
                      teacher_probability=.8, teacher_fraction=.79, mix_i_greedy_target=.2, mix_i_ppo_target=0,
                      mix_i_ppo_fraction=0, mix_i_greedy_episodes=9, mix_i_greedy_goals=2)
        self.log(dict(common, iteration=1, k_scratch=False))
        self.assertEqual(self.card()["result_row"]["K 初始化"], "迁移训练")
        self.log(dict(common, iteration=2, k_scratch=True))
        card = self.card()
        self.assertIn("Mix K · 从零训练", card["feedback"])
        self.assertIn("蒸馏预热", card["feedback"])
        self.assertIn("实际学习率 3e-05", card["feedback"])
        self.assertIn("教师示范目标 80.00%", card["feedback"])
        self.assertIn("确定性目标 20.00%", card["feedback"])
        self.assertIn("PPO 探索目标 0.00%", card["feedback"])
        row = card["result_row"]
        self.assertEqual(row["回合数"], 9)
        self.assertEqual(row["混采阶段"], "warmup")
        self.assertEqual(row["训练阶段"], "蒸馏预热")
        self.assertEqual(row["末轮实际学习率"], .00003)
        self.assertEqual(row["末轮教师实控(%)"], 79)
        self.assertEqual(row["末轮教师目标(%)"], 80)
        self.assertEqual(row["末轮确定性目标(%)"], 20)
        self.assertEqual(row["末轮 PPO 探索目标(%)"], 0)
        self.log(dict(common, iteration=3, k_scratch=True, mixed_phase="early"))
        self.assertNotIn("蒸馏预热", self.card()["feedback"])
        self.assertEqual(self.card()["result_row"]["回合数"], 9)

    def test_k_native_tensorboard_keeps_older_mirror_indices(self):
        from toy_monitor.tb import _distill_scalars, _tb_values
        self.assertEqual(dict(_tb_values(dict(mixed_variant="H")))["ToyState/mixed_variant"], 6)
        self.assertEqual(dict(_tb_values(dict(mixed_variant="K")))["ToyState/mixed_variant"], 7)
        row = {"ToyState/mixed_variant": 6, "mixed_variant": "H"}
        _distill_scalars(row)
        self.assertEqual(row["mixed_variant"], "H")
        row["k_inputs"] = "pure"
        _distill_scalars(row)
        self.assertEqual(row["mixed_variant"], "K")

    def test_joint_policy_excludes_exploration_from_the_deployment_score(self):
        row = dict(task="toys-distill", curriculum="mixed", mixed_variant="H", profile="m",
                   adaptive_distill="adaptive_v2", student_phase="joint", mix_i="mix_i_v1",
                   teacher_fraction=0., teacher_probability=0., mixed_phase="late", toys=48,
                   mix_i_greedy_target=.4, mix_i_ppo_target=.6, mix_i_ppo_fraction=.6,
                   ppo_samples=700, mix_i_point_draws=60, dr_tof_age_ms_mean=81.,
                   student_only=scores(100, 91, 61), teacher_only=scores(0, 0, 0))
        for role, result in (("greedy", scores(40, 31, 1)), ("ppo", scores(60, 60, 60))):
            row.update({f"mix_i_{role}_{k}": v for k, v in result.items()})
        self.log(dict(row, iteration=2000))
        card = self.card()
        self.assertEqual(card["latest"]["student_episodes"], 40)
        self.assertEqual(card["latest"]["rolling_episodes"], 40)
        self.assertEqual(card["latest"]["rolling_gentle_goal_rate"], .025)
        self.assertEqual(card["latest"]["student_goal_rate"], .775)
        self.assertEqual(card["diagnosis"]["student"]["gentle_goals"], 1)
        for text in (card["feedback"], card["diagnosis"]["brief"]):
            for word in ("Mix I · Memory M", "教师仅标注", "确定性学生", "同档 PPO 探索",
                         "轻碰达标率 100.00%", "轻碰达标率 2.50%", "探索实控 60.00%",
                         "有效起摆采样数 60", "探索样本 700", "ToF 平均帧龄 81 ms"):
                self.assertIn(word, text)
            self.assertNotIn("本档阶段", text)
        # A partial log with only combined totals must not fabricate greedy evidence.
        self.log(dict({k: v for k, v in row.items() if not k.startswith("mix_i_greedy_")},
                      iteration=2001, mix_i_full_dr=1))
        card = self.card()
        self.assertEqual(card["latest"]["rolling_episodes"], 0)
        self.assertIsNone(card["latest"].get("student_goal_rate"))

    def test_adaptive_layout_keeps_control_and_supervision_separate(self):
        row = dict(task="toys-distill", curriculum="mixed", mixed_variant="D", mixed_phase="middle",
                   adaptive_distill="adaptive_v1", student_phase="distill", toys=64,
                   mix_g_stage=2, mix_g_next_stage=2, mix_g_streak=1, mix_g_decision="pass",
                   mix_g_student_episodes=1200, mix_g_teacher_episodes=400,
                   mix_g_goal_rate=.9, mix_g_gentle_rate=.3, mix_g_teacher_goal_rate=.92,
                   mix_g_teacher_gentle_rate=.5, mix_g_gentle_gap=.2, mix_g_event_ratio=1.5,
                   mix_g_peak_gap_n=-5, mix_g_base_beta=.3, mix_g_assist=.15,
                   teacher_probability=.45, teacher_fraction=.44, student_only=scores(9, 8, 3),
                   landing_observed_count=3, landing_observed_error_cm=7.5,
                   fk_touchdown_count=8, fk_touchdown_xy_error_cm=1.8, fk_touchdown_vz_mae_mps=.12,
                   fk_measured_count=3, fk_measured_xy_error_cm=2.4, support_bce=.15,
                   future_risk_steps=6, future_risk_samples=160, future_contact_pred=.04)
        self.log(dict(row, iteration=200))
        card = self.card()
        self.assertEqual(card["latest"]["adaptive_distill"], "adaptive_v1")
        self.assertEqual(card["latest"]["mix_g_next_stage"], 2)
        self.assertEqual(card["curves"]["fk_touchdown_xy_error_cm"], [[200, 1.8]])
        for text in (card["feedback"], card["diagnosis"]["brief"]):
            for term in ("自适应混合 · Mix D", "自适应阶段 2/4", "连过 1/2 窗", "通过一窗",
                         "基础接管 30.00%", "困难档额外接管 15.00%", "教师实控 44.00%",
                         "本布局累计 · 学生 1200 回合", "教师 400 回合", "+20.00 个百分点",
                         "学生−教师）-5.00 N", "触地 XY 误差 cm 1.8", "垂速 MAE m/s 0.12",
                         "自主执行后关节 FK", "XY 误差 cm 2.4", "接触预测率 4.00%", "落足支持 BCE"):
                self.assertIn(term, text)
            self.assertNotIn("按训练进度抽样", text)
            self.assertIn("旧版接触记录对教师计划", text)
            self.assertIn("XY 偏差 cm 7.5", text)
            self.assertNotIn("实际触地", text)
        self.log(dict(row, iteration=201, mix_g_stage=4, mix_g_next_stage=4, teacher_fraction=0.,
                      mix_g_teacher_episodes=0, fk_touchdown_count=0, fk_measured_count=0,
                      future_risk_samples=0, mix_g_decision="autonomous"))
        card = self.card()
        self.assertEqual(card["phase"], "学生实控 · 教师标注")
        self.assertEqual(card["latest"]["rolling_episodes"], 9)
        for key in ("fk_touchdown_xy_error_cm", "fk_measured_xy_error_cm", "mix_g_gentle_gap",
                    "mix_g_event_ratio", "mix_g_teacher_goal_rate", "future_contact_pred"):
            self.assertNotIn(key, card["latest"])
        self.assertIn("本轮暂无完整的自主风险标签", card["feedback"])
        self.log(dict(row, iteration=202, student_phase="ppo", mix_g_stage=4, mix_g_next_stage=4,
                      teacher_fraction=0., mix_g_decision="autonomous", mix_g_teacher_episodes=0, ppo_samples=500))
        card = self.card()
        self.assertEqual(card["phase"], "PPO 微调")
        self.assertIn("PPO 微调 · 自主样本 500", card["feedback"])
        self.assertEqual(card["latest"]["rolling_episodes"], 9)
        self.assertIn("通过一窗", feedback_at([self.src], card["id"], 200)["feedback"])

    def test_per_count_v2_checks_demotion_autonomy_and_foot_evidence(self):
        stages = {f"mix_v2_stage_{n}": 4 for n in (4, 8, 12, 16, 24, 32, 48, 64, 80)}
        row = dict(task="toys-distill", curriculum="mixed", mixed_variant="D",
                   adaptive_distill="adaptive_v2", start_mode="mixed", student_phase="distill", toys=80,
                   mix_g_stage=4, mix_g_next_stage=4, mix_g_streak=0, mix_g_decision="autonomous",
                   mix_g_student_episodes=400, mix_g_teacher_episodes=0, mix_v2_reference_gentle_gap=.06,
                   mix_v2_reference_peak_gap_n=4, mix_v2_reference_event_ratio=1.25,
                   teacher_fraction=0., student_only=scores(12, 11, 7), mix_v2_global_stage=4,
                   mix_v2_full_exam=True, mix_v2_dr_verified=True, mix_v2_dr_stage=4, mix_v2_failures=0,
                   mix_v2_landing_count=256, mix_v2_landing_error_cm=5., mix_v2_landing_pass=True,
                   mix_v2_demoted=False, mix_v2_graduated=9, mix_v2_verified=9, mix_v2_ppo_ready=True,
                   candidate_count=120, candidate_bce=.2, candidate_top1_safe_rate=.8, candidate_rank_loss=.15,
                   candidate_plan_count=64, liftoff_count=16,
                   candidate_plan_error_cm=2.4, liftoff_plan_error_cm=3.5, foot_query_coverage=.75,
                   landing_observed_count=14, landing_observed_error_cm=3., **stages)
        self.log(dict(row, iteration=201))
        card = self.card()
        for k in stages:
            self.assertEqual(card["latest"][k], 4)
        self.assertEqual(card["curves"]["foot_query_coverage"], [[201, .75]])
        self.assertEqual(card["curves"]["mix_v2_landing_error_cm"], [[201, 5.]])
        for text in (card["feedback"], card["diagnosis"]["brief"]):
            for label in ("分档自适应 V2", "九档最低阶段 4/4", "全自主 9/9 档", "自主满 DR 复核通过 9/9 档",
                          "混合起步", "采样强度已核验", "已满足 PPO 条件", "80 个→4", "自主承重触地对教师计划",
                          "本档自主满 DR 复核通过",
                          "有效触地次数 256", "按次加权 XY 偏差 cm 5", "触地项通过", "独立评估需另行运行",
                          "首选候选安全率 80.00%", "候选计划误差 cm 2.4", "起摆计划误差 cm 3.5",
                          "分足历史证据覆盖率 75.00%", "相对本档冻结教师基准", "+6.00 个百分点"):
                self.assertIn(label, text)
            self.assertNotIn("每窗 4 个", text)
        self.log(dict(row, iteration=202, mix_g_next_stage=3, mix_g_decision="hold", mix_v2_demoted=True,
                      mix_v2_stage_80=3, mix_v2_global_stage=3, mix_v2_ppo_ready=False,
                      mix_v2_graduated=8, mix_v2_verified=8, candidate_plan_count=0,
                      liftoff_count=0, landing_observed_count=0))
        card = self.card()
        self.assertIn("本档阶段 4/4 → 3", card["feedback"])
        self.assertIn("本档连续未达标，回退一级", card["feedback"])
        self.assertIn("尚未满足 PPO 条件", card["feedback"])
        self.assertEqual(card["latest"]["candidate_bce"], .2)
        for k in ("candidate_rank_loss", "candidate_plan_error_cm", "liftoff_plan_error_cm", "landing_observed_error_cm"):
            self.assertNotIn(k, card["latest"])
        self.log(dict(row, iteration=203, candidate_count=0, candidate_plan_count=0))
        latest = self.card()["latest"]
        for k in ("candidate_bce", "candidate_top1_safe_rate", "foot_query_coverage"):
            self.assertNotIn(k, latest)
        report = feedback_at([self.src], card["id"], 201)["feedback"]
        self.assertIn("80 个→4", report)
        self.assertNotIn("回退一级", report)

    def test_v2_landing_gate_requires_closed_full_dr_autonomous_map(self):
        row = dict(task="toys-distill", curriculum="mixed", mixed_variant="D",
                   adaptive_distill="adaptive_v2", student_phase="distill", toys=64,
                   mix_g_stage=4, mix_g_next_stage=4, mix_g_decision="hold",
                   teacher_probability=0., mix_v2_full_exam=True, mix_v2_dr_verified=True,
                   mix_v2_landing_count=300, mix_v2_landing_error_cm=5.1, mix_v2_landing_pass=False,
                   landing_observed_count=22, landing_observed_error_cm=2.5)
        self.log(dict(row, iteration=1))
        card = self.card()
        for term in ("本轮自主承重触地", "XY 偏差 cm 2.5", "本图累计自主承重触地",
                     "按次加权 XY 偏差 cm 5.1", "触地项未通过", "≥256 次", "≤5 cm"):
            self.assertIn(term, card["feedback"])
        self.log(dict(row, iteration=2, mix_g_decision="insufficient", mix_v2_landing_count=None,
                      mix_v2_landing_error_cm=None))
        self.assertIn("整图触地记录缺失", self.card()["feedback"])
        self.log(dict(row, iteration=3, mix_g_decision="collect", mix_v2_landing_count=0,
                      mix_v2_landing_error_cm=0.))
        card = self.card()
        self.assertIn("待整图结算", card["feedback"])
        self.assertNotIn("mix_v2_landing_error_cm", card["latest"])
        self.assertNotIn("mix_v2_landing_pass", card["latest"])
        for step, changes in enumerate((dict(mix_g_stage=3), dict(teacher_probability=.1),
                                        dict(mix_v2_full_exam=False), dict(student_phase="ppo")), 4):
            self.log(dict(row, iteration=step, **changes))
            card = self.card()
            self.assertEqual(card["latest"]["mix_v2_landing_count"], 300)
            self.assertNotIn("mix_v2_landing_pass", card["latest"])
            self.assertNotIn("整图有效承重触地", card["feedback"])

    @unittest.skipUnless(find_spec("tensorboard"), "optional TensorBoard dependency")
    def test_adaptive_tensorboard_enums(self):
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        from tensorboard.summary.writer.event_file_writer import EventFileWriter
        writer = EventFileWriter(str(self.root))
        self.addCleanup(writer.close)
        tags = {"ToyState/task": 0, "ToyState/curriculum": 2, "ToyState/mixed_variant": 2,
                "ToyState/adaptive_distill": 0, "ToyState/mix_g_decision": 8, "ToyState/student_phase": 0,
                "train/mix_g_stage": 1, "train/mix_g_next_stage": 2, "train/mix_g_streak": 0,
                "train/joint_mae_rad": .04}
        event = Summary(value=[Summary.Value(tag=k, simple_value=v) for k, v in tags.items()])
        writer.add_event(Event(step=1234, summary=event))
        writer.flush()
        card = self.card()
        self.assertEqual(card["latest"]["mix_g_decision"], "promote")
        self.assertIn("自适应阶段 1/4 → 2", card["feedback"])
        self.assertIn("连过 2/2 窗", card["feedback"])
        tags.update({"ToyState/adaptive_distill": 1, "ToyState/start_mode": 2,
                     "train/mix_v2_stage_80": 1, "train/mix_v2_global_stage": 1,
                     "train/mix_v2_full_exam": 1, "train/mix_v2_dr_verified": 0})
        event = Summary(value=[Summary.Value(tag=k, simple_value=v) for k, v in tags.items()])
        writer.add_event(Event(step=1235, summary=event))
        writer.flush()
        card = self.card()
        self.assertEqual(card["latest"]["adaptive_distill"], "adaptive_v2")
        self.assertEqual(card["latest"]["start_mode"], "approach")
        self.assertIn("本档阶段 1/4 → 2", card["feedback"])
        self.assertIn("连过 2/2 个布局", card["feedback"])
        self.assertIn("采样强度未核验", card["feedback"])
        self.assertNotIn("通过一窗", card["feedback"])
        tags.update({"ToyState/mix_g_decision": 6, "train/mix_g_stage": 4, "train/mix_g_next_stage": 4,
                     "train/mix_v2_dr_verified": 1, "train/mix_v2_landing_count": 280,
                     "train/mix_v2_landing_error_cm": 6.5, "train/mix_v2_landing_pass": 0})
        event = Summary(value=[Summary.Value(tag=k, simple_value=v) for k, v in tags.items()])
        writer.add_event(Event(step=1236, summary=event))
        writer.flush()
        card = self.card()
        self.assertEqual(card["latest"]["mix_v2_landing_error_cm"], 6.5)
        self.assertIn("触地项未通过", card["feedback"])

    def test_mixed_variants_and_missing_labels_do_not_fabricate_windows(self):
        common = dict(task="toys-distill", curriculum="mixed", toys=64, mixed_phase="middle",
                      mixed_progress=.4, mixed_layout=8, teacher_fraction=0,
                      joint_mae_rad=.02, copy_mae_rad=.04, student_only=scores(6, 5, 3))
        self.log(
            dict(common, iteration=20, mixed_variant="B", plan_residual_abs_rad=.01,
                 plan_joint_mae_gain_rad=-.004),
            dict(common, iteration=21, mixed_variant="D", foot_history_share=.75,
                 foot_rear_history_share=0, foot_read_support_cells=2.25, foot_correction_abs_rad=.002),
            dict(common, iteration=22, mixed_variant="F", future_risk_samples=0, future_contact_pred=0,
                 future_contact_pred_FR=0, future_hard_rate_RL=0, future_hard_brier=0),
        )
        card = self.card()
        self.assertEqual(card["latest"]["rolling_episodes"], 6)
        self.assertEqual(card["course"], "混合难度 · Mix F")
        self.assertIn("中期 · 计划进度 40.00% · 布局 #8", card["feedback"])
        for item in ("--toys", "未记录学生课程窗", "含示范样本", "重碰 Brier", "接触预测率"):
            self.assertNotIn(item, card["feedback"])
        for key in ("future_contact_pred", "future_contact_pred_FR", "future_hard_rate_RL"):
            self.assertNotIn(key, card["latest"])
        b = feedback_at([self.src], card["id"], 20)["feedback"]
        d = feedback_at([self.src], card["id"], 21)["feedback"]
        self.assertIn("Mix B", b)
        self.assertIn("正值更好） -0.004", b)
        self.assertIn("Mix D", d)
        self.assertIn("每步可落足格 2.25", d)
        self.assertIn("后方历史可落点占比 0.00%", d)
        self.assertNotIn("禁落格", d)

    def test_warning_counts_and_empty_denominator(self):
        self.log(dict(iteration=1, task="toys-distill", future_risk_samples=120,
                      warn80_120_onsets=5, warn80_120_detected=4,
                      warn80_120_quiet=50, warn80_120_false=3,
                      warn80_200_onsets=0, warn80_200_recall=0,
                      field_rank="swept_v1", risk_field_brier=.08))
        card = self.card()
        self.assertEqual(card["latest"]["field_rank"], "swept_v1")
        self.assertEqual(card["curves"]["warn80_120_recall"], [[1, .8]])
        self.assertNotIn("warn80_200_recall", card["latest"])
        for line in ("提前 80 ms 重碰预警", "召回率 80.00%", "误报率 6.00%", "Risk Field"):
            self.assertIn(line, card["feedback"])

    def test_lead_window_counts_are_distinct_from_exact_warning_and_never_carried(self):
        from toy_monitor import distill

        row = dict(task="toys-distill", mixed_variant="K", k_inputs="memory", student_phase="joint",
                   lead80_samples=100, lead80_positives=20, lead80_tp=10, lead80_fp=2,
                   lead80_rl_samples=25, lead80_rl_positives=8, lead80_rl_tp=6, lead80_rl_fp=1,
                   lead80_rr_samples=25, lead80_rr_positives=0, lead80_rr_tp=0, lead80_rr_fp=1,
                   lead80_recall=1, lead80_fpr=1, lead80_precision=1, lead80_threshold=.05,
                   lead80_brier=.12, lead80_bss=.25, lead80_ap=.58, lead80_loss=.1, lead80_weight=.01,
                   warn80_120_onsets=5, warn80_120_detected=4)
        self.log(dict(row, iteration=1, lead80_tp=0), dict(row, iteration=2))
        card = self.card()
        self.assertEqual(card["curves"]["lead80_recall"], [[1, 0], [2, .5]])
        self.assertEqual(card["latest"]["lead80_precision"], 10 / 12)
        self.assertEqual(card["latest"]["lead80_fpr"], .025)
        filtered = distill.normalize(dict(card["latest"]))
        self.assertEqual(filtered["lead80_rl_recall"], .75)
        self.assertEqual(filtered["lead80_rl_precision"], 6 / 7)
        self.assertEqual(filtered["lead80_rl_fpr"], 1 / 17)
        self.assertNotIn("lead80_rr_recall", filtered)
        self.assertIn("RL 召回率 75.00%", card["feedback"])
        self.assertEqual(card["result_row"]["末轮确定性[80,120)ms召回率(%)"], 50)
        self.assertEqual(card["result_row"]["末轮确定性[80,120)msRL召回率(%)"], 75)
        self.assertIsNone(card["result_row"]["末轮确定性[80,120)msRR召回率(%)"])
        self.assertEqual(card["result_row"]["分窗重碰预警权重"], .01)
        self.assertEqual(card["result_row"]["末轮120ms窗提前80ms召回率(%)"], 80)
        for label in ("阈值 5.00%", "精确率 83.33%", "分箱近似 AP 58.00%", "恰好 +80 ms"):
            self.assertIn(label, card["feedback"])
        row = {k: v for k, v in row.items() if not k.startswith(("lead80_rl_", "lead80_rr_"))}
        self.log(dict(row, iteration=3, lead80_tp=0, lead80_fp=0, lead80_positives=0))
        card = self.card()
        self.assertEqual(card["latest"]["lead80_fpr"], 0)
        for key in ("lead80_recall", "lead80_precision", "lead80_bss", "lead80_ap"):
            self.assertNotIn(key, card["latest"])
        self.assertIsNone(card["result_row"]["末轮确定性[80,120)ms召回率(%)"])
        self.log(dict(row, iteration=4, lead80_samples=0, lead80_tp=0, lead80_fp=0, lead80_positives=0))
        card = self.card()
        for key in ("lead80_fpr", "lead80_brier", "lead80_rl_recall"):
            self.assertNotIn(key, card["latest"])
        self.assertEqual(card["latest"]["lead80_loss"], .1)
        self.log(dict(row, iteration=5, lead80_samples=20, lead80_fp=0))
        card = self.card()
        self.assertNotIn("lead80_fpr", card["latest"])
        self.assertNotIn("lead80_bss", card["latest"])
        self.log(dict(iteration=6, task="toys-distill", lead80_recall=.95))
        card = self.card()
        self.assertNotIn("lead80_recall", card["latest"])
        self.assertNotIn("首次重碰", card["feedback"])

    def test_legacy_brier_skill_uses_same_row_and_needs_both_classes(self):
        row = dict(task="toys-distill", future_risk_samples=120, future_hard_brier=.12)
        self.log(dict(row, iteration=1, future_hard_rate=.2))
        card = self.card()
        self.assertAlmostEqual(card["result_row"]["末轮120ms重碰 BSS"], .25)
        self.assertIn("重碰 BSS 0.25", card["feedback"])
        self.log(dict(row, iteration=2, future_hard_rate=.1))
        self.assertLess(self.card()["latest"]["future_hard_bss"], 0)
        for i, rate in enumerate((0, 1, None), 3):
            self.log(dict(row, iteration=i, future_hard_rate=rate, future_hard_bss=0))
            self.assertNotIn("future_hard_bss", self.card()["latest"])

    def test_future_risk_and_arrival_breakdown(self):
        self.log(dict(iteration=42, task="toys-distill", curriculum="mixed", mixed_variant="F",
                      toys=16, next_toys=80, future_risk_samples=80, future_risk_loss=.16,
                      risk_weight=0, future_risk_weight=.01, future_risk_steps=6,
                      future_contact_rate=.1, future_contact_pred=.08, future_contact_brier=.04,
                      future_hard_pred=.01, future_hard_brier=.009, risk_correction_abs_rad=.002,
                      future_hard_pred_RL=.02, future_contact_pred_FL=.03, future_contact_rate_FL=0,
                      student_only=dict(scores(10, 8, 2), arrival_events_only=1, arrival_peak_only=2,
                                        arrival_both=3)))
        card = self.card()
        self.assertEqual(card["latest"]["future_hard_pred_RL"], .02)
        self.assertEqual(card["curves"]["future_contact_pred"], [[42, .08]])
        for text in (card["feedback"], card["diagnosis"]["brief"]):
            for term in ("下一轮 80 个玩具", "仅次数超限 1，仅峰力超限 2，两项均超 3",
                         "单步风险权重 0，前瞻风险权重 0.01，风险预测步数 6",
                         "120 ms 碰撞预测", "有效腿时刻 80", "接触实测率 10.00%", "接触预测率 8.00%",
                         "重碰 Brier 0.009", "FL 实测 0.00%，FL 预测 3.00%", "RL 预测 2.00%",
                         "风险修正 rad 0.002"):
                self.assertIn(term, text)
            self.assertNotIn("重碰实测率", text)
            self.assertNotIn("RR 预测", text)

    @unittest.skipUnless(find_spec("tensorboard"), "optional TensorBoard dependency")
    def test_mixed_tensorboard_variants_and_uppercase_leg_tags(self):
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        from tensorboard.summary.writer.event_file_writer import EventFileWriter

        writer = EventFileWriter(str(self.root))
        self.addCleanup(writer.close)
        for i, variant in enumerate("ABCDEF"):
            tags = {"ToyState/task": 0, "ToyState/curriculum": 2, "ToyState/mixed_variant": i,
                    "ToyState/mixed_phase": 2, "train/joint_mae_rad": .03}
            if variant == "F":
                tags.update({"train/future_risk_samples": 12, "train/future_contact_rate_FR": .25,
                             "train/future_contact_pred_FR": .125, "train/future_hard_pred_RR": .01})
            summary = Summary(value=[Summary.Value(tag=k, simple_value=v) for k, v in tags.items()])
            writer.add_event(Event(step=i+1, summary=summary))
            writer.flush()
            card = self.card()
            self.assertEqual(card["latest"]["mixed_variant"], variant)
            self.assertIn("混合难度 · Mix " + variant, card["feedback"])
            self.assertIn("后期", card["feedback"])
        self.assertIn("FR 实测 25.00%，FR 预测 12.50%", card["feedback"])
        self.assertIn("RR 预测 1.00%", card["feedback"])
        for index, (mode, name) in enumerate(_K_MODES):
            tags = {"ToyState/task": 0, "ToyState/mixed_variant": 6, "ToyState/k_inputs": index,
                    "ToyState/student_phase": 2, "train/joint_mae_rad": .02, "train/ppo_kl_stop": 1,
                    "ToyState/mixed_phase": 3, "train/k_scratch": 1, "train/learning_rate": .00003,
                    "train/lead80_samples": 200, "train/lead80_positives": 10,
                    "train/lead80_tp": 1, "train/lead80_fp": 3, "train/lead80_threshold": .05,
                    "train/lead80_rr_samples": 50, "train/lead80_rr_positives": 4,
                    "train/lead80_rr_tp": 1, "train/lead80_rr_fp": 1,
                    "train/future_risk_samples": 16, "train/future_hard_rate_RR": .125}
            summary = Summary(value=[Summary.Value(tag=k, simple_value=v) for k, v in tags.items()])
            writer.add_event(Event(step=7+index, summary=summary))
            writer.flush()
            card = self.card()
            row = card["result_row"]
            self.assertEqual(row["实验/课程"], name + " · 从零训练")
            self.assertEqual(row["训练阶段"], "蒸馏预热")
            self.assertAlmostEqual(row["末轮实际学习率"], .00003)
            self.assertEqual(row["K 输入"], mode)
            self.assertEqual(row["末轮 PPO 触发 KL 早停"], 1)
            self.assertEqual(row["末轮120ms右后重碰实测(%)"], 12.5)
            self.assertEqual(row["末轮确定性[80,120)ms精确率(%)"], 25)
            self.assertEqual(card["latest"]["lead80_rr_tp"], 1)
            self.assertEqual(card["latest"]["lead80_rr_recall"], .25)
            self.assertEqual(row["末轮确定性[80,120)msRR精确率(%)"], 50)
            self.assertIn("RR 召回率 25.00%", card["feedback"])

    def test_rolling_curves_use_student_episodes_not_teacher_or_window(self):
        self.log(old_row(1, student_only=scores(1, 1, 1, 1)),
                 old_row(2, seed=31518, student_only=scores(9, 4, 2, 1),
                         teacher_only=scores(10, 10, 10), window_episodes=320, window_goal_rate=.95),
                 old_row(3, seed=31518))
        card = self.card()
        for key, expected in (("goal", .5), ("gentle_goal", .3), ("clean_goal", .2), ("timeout", .5)):
            name = f"rolling_{key}_rate"
            self.assertEqual(card["curves"][name][-2:], [[2, expected], [3, expected]])
            self.assertEqual(card["latest"][name], expected)
        self.assertEqual(card["latest"]["rolling_episodes"], 10)
        self.assertIn("超时率 50.00%", card["feedback"])
        self.log(old_row(4, toys=6, student_only=scores(6, 2, 1)))
        self.assertEqual(self.card()["latest"]["rolling_episodes"], 6)

    def test_rolling_sparse_partial_and_stale_metrics(self):
        from toy_monitor.distill import with_rolling
        data = [old_row(i, student_only=scores(1, 1, 1)) for i in range(1, 102)]
        data[0]["student_only"] = dict(episodes=5, goal_rate=.4)
        data += [old_row(104), old_row(105, student_only=scores(5, 2, 1)),
                 old_row(106, teacher_iteration=22317), old_row(107, teacher_iteration=22317, vision_dr="v25")]
        rows = with_rolling(data)
        self.assertNotIn("rolling_episodes", data[0])
        self.assertEqual(rows[1]["rolling_goal_rate"], .5)
        self.assertIsNone(rows[99]["rolling_timeout_rate"])
        self.assertEqual(rows[100]["rolling_timeout_rate"], 0.)
        self.assertEqual(rows[100]["rolling_episodes"], 100)
        for row in (rows[101], rows[103], rows[104]):
            self.assertEqual(row["rolling_episodes"], 0)
            self.assertIsNone(row["rolling_goal_rate"])

    def test_student_diagnostics_for_motion_and_seeds(self):
        self.log(old_row(17, student_only=scores(7, 2, 1), joint_mae_rad=.06,
                         copy_mae_rad=.05, vision_seed_mode="layout", course_reference_applied=True))
        brief = self.card()["feedback"]
        for label in ("120.00%", "未优于复制上帧", "地图独立", "教师评估校准"):
            self.assertIn(label, brief)

    def setUp(self):
        data = tempfile.TemporaryDirectory()
        self.addCleanup(data.cleanup)
        self.root = Path(data.name)
        self.source = dict(root=str(self.root), name="4004", gpu=False)
        self.args, _ = options(["--tail", "3"])
        self.src = Source(self.source, self.args)

    def log(self, *rows, progress=None):
        with (self.root / "metrics.jsonl").open("a") as file:
            for row in rows:
                print(json.dumps(row), file=file)
        if progress:
            (self.root / "progress.json").write_text(json.dumps(progress))

    def card(self, scope="active"):
        self.src.poll()
        state = view([self.src], self.args, scope=scope)
        self.assertTrue(state["hosts"][0]["online"], state["hosts"][0]["warnings"])
        json.dumps(state, allow_nan=False)
        (card,) = state["runs"]
        return card

    def test_legacy_15048_with_no_autonomous_episodes_or_known_checkpoint(self):
        self.log(old_row(15048, teacher_fraction=1., teacher_probability=1.))
        card = self.card()
        self.assertTrue(card["distill"])
        self.assertEqual(card["phase"], "教师示范")
        self.assertEqual(card["course"], "学生课程")
        self.assertEqual(card["sps"], 5461)  # steps is cumulative, not per iteration
        self.assertEqual(card["seconds"], 1.5)
        self.assertIn("物理图", card["graph"])
        self.assertNotIn("actor_graph", card["latest"])
        self.assertEqual(card["latest"]["course_window"], 2048)
        self.assertIsNone(card["latest"]["student_goal_rate"])
        self.assertIsNone(card["saved"])
        self.assertEqual(card["diagnosis"]["student"]["episodes"], 0)
        for term in ("#15048", "保存轮次未记录", "学生窗 0/2048", "关节 MAE", "0.05"):
            self.assertIn(term, card["feedback"])
        for term in ("到达率 0.00%", "WM损失", "本轮分项", "缺少有效训练指标", "教师存档玩具", "课程上限"):
            self.assertNotIn(term, card["feedback"])
        self.assertNotIn("随机域实测", card["feedback"])
        self.assertNotIn("按物理随机域", card["feedback"])

    def test_measured_dr_and_weighted_autonomous_groups(self):
        self.log(
            old_row(1, student_only=scores(10, 2, 1), dr_physics_full_share=.125,
                    dr_full_episodes=1, dr_full_goals=1, dr_full_gentle_goals=1,
                    dr_weak_episodes=9, dr_weak_goals=1, dr_weak_gentle_goals=0),
            old_row(2, student_only=scores(10, 3, 2), teacher_only=scores(25, 25, 25),
                    dr_full_episodes=9, dr_full_goals=2, dr_full_gentle_goals=1,
                    dr_weak_episodes=1, dr_weak_goals=1, dr_weak_gentle_goals=1,
                    dr_physics_full_share=.75, dr_floor_mu_min=.25, dr_floor_mu_max=1.5,
                    dr_command_ms_mean=12, dr_feedback_ms_mean=0, dr_vision_heavy_share=.5,
                    dr_vision_strength_mean=.2, dr_vision_delay_ms_mean=47, dr_vision_ramp=.6),
        )
        card = self.card()
        self.assertEqual(card["latest"]["dr_vision_delay_ms_mean"], 47)
        for text in (card["feedback"], card["diagnosis"]["brief"]):
            for part in ("物理全强度占比 75.00%", "地面摩擦系数最小值 0.25", "地面摩擦系数最大值 1.5",
                         "平均指令延迟 12 ms", "平均反馈延迟 0 ms", "视觉强档占比 50.00%",
                         "视觉平均强度 20.00%", "基础延迟（不含抖动） 47 ms", "新重置回合视觉强度上限 60.00%",
                         "全强度 10 回合，到达率 30.00%，轻碰达标率 20.00%",
                         "弱随机 10 回合，到达率 20.00%，轻碰达标率 10.00%"):
                self.assertIn(part, text)
        previous = feedback_at([self.src], card["id"], 1)["feedback"]
        self.assertIn("物理全强度占比 12.50%", previous)
        self.assertNotIn("基础延迟", previous)
        self.assertIn("全强度 1 回合，到达率 100.00%", previous)
        self.assertIn("弱随机 9 回合，到达率 11.11%，轻碰达标率 0.00%", previous)

    def test_dr_missing_group_and_level_change(self):
        self.log(
            old_row(1, dr_full_episodes=20, dr_full_goals=19, dr_full_gentle_goals=4),
            old_row(2, toys=8, dr_full_episodes=0, dr_full_goals=0, dr_full_gentle_goals=0,
                    dr_weak_episodes=20, dr_weak_goals=12),
        )
        self.assertNotIn("按物理随机域", self.card()["feedback"])

    def test_teacher_checkpoint_and_cap_never_replace_student_level(self):
        self.log(
            old_row(1, teacher_toys=64, course_max_toys=80, student_only=scores(6, 6, 6)),
            old_row(2, teacher_toys=80, course_max_toys=80, student_only=scores(4, 2, 1)),
        )
        card = self.card()
        self.assertEqual(card["curves"]["toys"], [[1, 4], [2, 4]])
        self.assertEqual(card["diagnosis"]["student"]["episodes"], 4)
        for name, count in (("toys", 4), ("teacher_toys", 80), ("course_max_toys", 80)):
            self.assertEqual(card["latest"][name], count)
        for output in (card["feedback"], card["diagnosis"]["brief"]):
            for text in ("学生当前玩具 4", "教师存档玩具 80", "学生课程上限 80"):
                self.assertIn(text, output)
            self.assertNotIn("满级达标", output)
        previous = feedback_at([self.src], card["id"], 1)["feedback"]
        self.assertIn("教师存档玩具 64", previous)
        self.assertIn("学生课程上限 80", previous)

    def test_weight_by_completed_episodes_not_rollouts_or_course_counters(self):
        common = dict(
            task="toys-distill", curriculum="progressive", teacher_fraction=.25,
            teacher_iteration=26638, teacher_demo_lanes=8, num_envs=256, rollout=32,
            course_window=512, course_required_streak=3, swing_mae_rad=.09, copy_mae_rad=.11,
            risk_brier=.012, terrain_mae_cm=1.75, teacher_only=scores(12, 12, 12, 12),
        )
        self.log(
            old_row(41, **common, window_episodes=400, window_goal_rate=.8, window_gentle_rate=.6,
                    student_only=scores(1, 1, 1, 1, 1, 20)),
            old_row(42, **common, seed=31518, window_episodes=409, window_goal_rate=.79,
                    window_gentle_rate=.59, student_only=scores(9, 2, 1, 0, 3, 100)),
            progress=dict(status="running", through=40),
        )
        card = self.card()
        self.assertEqual(card["saved"], 40)
        self.assertEqual(card["phase"], "混合采样")
        data = card["diagnosis"]
        self.assertEqual(data["teacher"]["episodes"], 24)
        self.assertEqual(data["teacher"]["goal_rate"], 1)
        student = data["student"]
        for key, value in dict(episodes=10, goal_rate=.3, clean_goal_rate=.1, gentle_goal_rate=.2,
                               events_per_episode=2.8, mean_peak_n=92, timeouts=7).items():
            self.assertAlmostEqual(student[key], value, msg=key)
        self.assertEqual(card["latest"]["student_goals"], 2)
        self.assertEqual(card["latest"]["teacher_goals"], 12)
        self.assertAlmostEqual(data["progress"], 409 / 512)
        self.assertEqual(card["curves"]["window_goal_rate"], [[41, .8], [42, .79]])
        for term in ("保存 #40", "409/512", "到达率 30.00%", "超时", "摆动 MAE", "Brier", "地形 MAE"):
            self.assertIn(term, card["feedback"])
        # Same row set from the incremental cursor must not count twice.
        self.assertEqual(self.card()["diagnosis"]["student"], student)

    def test_scoped_history_selected_step_excludes_future_and_keeps_earlier_decisions(self):
        self.log(
            old_row(1, course_decision="pass", course_streak=1, window_episodes=2050,
                    window_goal_rate=.82, window_gentle_rate=.67),
            old_row(2, student_only=scores(3, 2, 2), window_episodes=3,
                    window_goal_rate=2/3, window_gentle_rate=2/3),
            old_row(3, course_decision="promote", next_toys=6, next_level=1,
                    window_episodes=2048, window_goal_rate=.9, window_gentle_rate=.75),
            old_row(4, toys=6, level=1, student_only=scores(8, 5, 3), window_episodes=8,
                    window_goal_rate=.625, window_gentle_rate=.375),
            progress=dict(status="finished", through=4),
        )
        card = self.card(scope="history")
        self.assertEqual(card["diagnosis"]["student"]["episodes"], 8)
        self.assertIn("#3", card["diagnosis"]["trail"])
        self.assertIsNone(feedback_at([self.src], card["id"], 1))  # outside the chart tail
        record = feedback_at([self.src], card["id"], 2)
        self.assertEqual(record["latest"]["student_episodes"], 3)
        self.assertIn("#1", record["feedback"])
        self.assertIn("指定轮次", record["feedback"])
        for term in ("#3", "升级", "玩具 6", "保存 #4"):
            self.assertNotIn(term, record["feedback"])

    def test_fixed_difficulty_without_window_and_cli_brief(self):
        self.log(dict(iteration=14605, task="toys-distill", curriculum="fixed", toys=4,
                      teacher_fraction=0., joint_mae_rad=.031, student_only=scores(10, 7, 6)))
        card = self.card()
        self.assertEqual(card["course"], "固定难度")
        self.assertEqual(card["phase"], "学生自主")
        self.assertIsNone(card["diagnosis"]["progress"])
        config = self.root / "sources.json"
        config.write_text(json.dumps({"sources": [self.source]}))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["--config", str(config), "--brief"]), 0)
        brief = output.getvalue()
        for term in ("#14605", "固定难度", "学生蒸馏", "70.00%", "60.00%", "关节 MAE"):
            self.assertIn(term, brief)
        self.assertNotIn("WM损失", brief)

    @unittest.skipUnless(find_spec("tensorboard"), "optional TensorBoard dependency")
    def test_native_tensorboard_separates_rollouts_and_masks_empty_rates(self):
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        from tensorboard.summary.writer.event_file_writer import EventFileWriter

        writer = EventFileWriter(str(self.root))
        self.addCleanup(writer.close)
        for i, student in enumerate((scores(4, 3, 2), scores(0, 0, 0)), 1):
            row = old_row(i, teacher_toys=80, course_max_toys=80,
                          dr_physics_full_share=.75, dr_vision_delay_ms_mean=52,
                          dr_full_episodes=student["episodes"], dr_full_goals=student["goals"],
                          dr_full_gentle_goals=student["gentle_goals"],
                          student_only=student, window_episodes=student["episodes"],
                          window_goal_rate=student["goal_rate"] or 0)
            for name, group in (("train", row), ("student_only", student)):
                for field, value in group.items():
                    if isinstance(value, (int, float)):
                        summary = Summary(value=[Summary.Value(tag=f"{name}/{field}", simple_value=value)])
                        writer.add_event(Event(step=i, summary=summary))
        writer.flush()
        card = self.card()
        self.assertEqual(card["input"], "TensorBoard")
        self.assertIn("学生当前玩具 4 · 学生课程上限 80 · 教师存档玩具 80", card["feedback"])
        self.assertIn("物理全强度占比 75.00%", card["feedback"])
        self.assertIn("全强度 4 回合，到达率 75.00%，轻碰达标率 50.00%", card["feedback"])
        self.assertEqual(card["latest"]["dr_vision_delay_ms_mean"], 52)
        self.assertTrue(card["distill"])
        self.assertEqual(card["diagnosis"]["student"]["episodes"], 4)
        self.assertIsNone(card["latest"]["window_goal_rate"])
        for name in ("student_goal_rate", "window_goal_rate"):
            self.assertEqual(card["curves"][name], [[1, .75], [2, None]])
        # FMN's original scalar writer omitted string fields.
        self.assertNotIn("course_decision", card["latest"])
