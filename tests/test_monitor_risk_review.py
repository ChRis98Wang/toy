"""Regression tests for windowed risk reports and independent simulation receipts."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from toy_monitor.__main__ import options, main
from toy_monitor.probe import _paired_results, _risk_run_id
from toy_monitor.risk_pair import compare
from toy_monitor.service import Source, export_all, feedback_at, view


def student(i=1, **changes):
    row = dict(iteration=i, seed=42+i//25, toys=48, task="toys-distill", curriculum="mixed",
               mixed_variant="K", k_inputs="concat", student_phase="ppo", motion_k="motion_v1",
               front_square=True, rl_finetune="student_ppo_v1", layout=i//25, source_iteration=5678,
               mix_i_ppo_target=.6, mix_i_greedy_target=.4, teacher_fraction=0.,
               critic="privileged-split", world_size=4, diagnostic_scope="local", global_envs=4096,
               student_only=dict(episodes=4, goals=3, gentle_goals=1, clean_goals=0, falls=1,
                                 mean_peak_n=90, events_per_episode=3),
               mix_i_ppo_episodes=5, mix_i_ppo_goals=1, mix_i_ppo_gentle_goals=0,
               ppo_samples=10, ppo_reward=-.25, ppo_kl_stop=False, ppo_exact_kl_after=.011,
               mix_i_cost_impact_hard=.1, mix_i_cost_impact_excess=.02, mix_i_cost_rear_contact=.03)
    row.update(changes)
    return row


class ReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args, _ = options([])
        self.source = Source(dict(name="unit", root=tmp.name, gpu=False), self.args)

    def card(self, rows=None):
        if rows is not None:
            (self.root / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.source.poll()
        cards = view([self.source], self.args, scope="student")
        self.assertTrue(cards["hosts"][0]["online"], cards["hosts"][0]["warnings"])
        return cards["runs"][0]

    def test_cross_layout_and_historical_weights(self):
        rows = [student(i) for i in range(1, 102)]
        rows[0]["student_only"]["episodes"] = 99999
        rows[0]["ppo_reward"] = 9000
        rows[40].update(action_probe_steps=75, action_probe_replay_max_rad=1e-6,
                        action_history_mae_rad=.03, action_history_prehard_rad=.09, action_probe_prehard_legs=0,
                        rl_delta_transformer_l2=.001)
        rows[-1].update(toys=80, student_only=dict(episodes=100, goals=7, gentle_goals=0,
                        events_per_episode=6, mean_peak_n=200), ppo_samples=1000, ppo_reward=.50,
                        ppo_exact_kl_after=.018, ppo_kl_stop=True, source_sha256="private_hash")
        card = self.card(rows)
        data = card["result_row"]
        self.assertEqual(data["窗口起轮"], 2)
        self.assertEqual(data["窗口轮数"], 100)
        self.assertEqual(data["回合数"], 100)
        self.assertEqual(data["近100轮学生局"], 496)
        self.assertEqual(data["近100轮PPO 探索局"], 500)
        self.assertAlmostEqual(data["近100轮学生到达率"], (297+7)/496)
        self.assertAlmostEqual(data["近100轮学生峰力N"], (396*90+100*200)/496)
        self.assertIn("80 玩具", data["近100轮分档"])
        self.assertAlmostEqual(data["近100轮每探索步净奖励"], (500-990*.25)/1990)
        self.assertAlmostEqual(data["近100轮三项代价"], .15)
        self.assertEqual(data["近100轮精确KL最大"], .018)
        self.assertEqual(data["近100轮早停次数"], 1)
        self.assertEqual(data["动作回放轮次"], 41)
        self.assertIsNone(data["逐腿记忆重碰前变化rad"])
        self.assertEqual(data["逐腿记忆动作变化rad"], .03)
        self.assertEqual(data["模块更新审计轮次"], 41)
        for text in (card["feedback"], card["short_feedback"]):
            for expected in ("学生强化学习", "K-Motion-Concat", "源学生 #5678", "近 100 轮", "#2–101",
                             "动作回放 #41", "特权三头", "无匹配的独立仿真", "记录卡本地"):
                self.assertIn(expected, text)
            for wrong in ("联合蒸馏", "教师仅标注", "按布局退出教师", "private_hash"):
                self.assertNotIn(wrong, text)
        hist = feedback_at([self.source], card["id"], 40)
        self.assertNotIn("动作回放轮次", hist["result_row"])
        self.assertNotIn("动作回放 #41", hist["short_feedback"])
        self.assertEqual(hist["result_row"]["窗口轮数"], 40)
        exported = export_all([self.source], self.args)["runs"][0]
        self.assertEqual(exported["result_row"], data)
        self.assertEqual(exported["short_feedback"], card["short_feedback"])

    def test_passive_html_archive_complete_blocks_only(self):
        dest = self.root / "reports"
        args, sources = options(["--local", str(self.root), "--report-dir", str(dest)])
        source, = sources
        source.spec["gpu"] = False
        path = self.root / "metrics.jsonl"
        def poll(count):
            with path.open("a") as out:
                for i in count:
                    print(json.dumps(student(i)), file=out)
            source.poll()
            self.assertTrue(source.public[0]["online"], source.public[0]["warnings"])
            return sorted(dest.glob("*.html"))
        self.assertEqual(poll(range(1, 100)), [])
        report, = poll([100, 101])
        text = report.read_text()
        self.assertIn("#1–100", text)
        self.assertIn("400 局", text)
        self.assertEqual(text.count("<tr>"), 101)
        self.assertNotIn("<td>101</td>", text)
        self.assertEqual(len(poll(range(102, 206))), 2)
        self.assertEqual(len(poll(range(207, 302))), 2)
        source.poll()
        self.assertEqual(len(list(dest.glob("*.html"))), 2)
        self.assertEqual(report.read_text(), text)

    def test_batch_read_does_not_trigger_archive(self):
        dest = self.root / "reports"
        self.source.report_dir = dest
        self.card([student(i) for i in range(1, 100)])
        with (self.root / "metrics.jsonl").open("a") as f:
            print(json.dumps(student(100)), file=f)
        export_all([self.source], self.args)
        self.assertFalse(dest.exists())

    def test_ppo_weights_and_single_tick_pooled(self):
        row = dict(adv_navigation_weight=1., adv_fall_weight=1., adv_toy_weight=1.25,
                   ppo_value_total_loss=.15, ppo_value_toy_loss=.02, warn80_120_onsets=2,
                   warn80_120_detected=1, warn80_120_quiet=100, warn80_120_false=4)
        rows = [student(1, **row), student(2, **row)]
        rows[1].update(ppo_samples=30, ppo_value_toy_loss=.06, warn80_120_onsets=8)
        data = self.card(rows)["result_row"]
        self.assertEqual(data["玩具优势权重"], 1.25)
        self.assertAlmostEqual(data["近100轮玩具价值损失"], .05)
        self.assertAlmostEqual(data["近100轮单点80ms用120ms召回率"], .2)
        self.assertAlmostEqual(data["近100轮单点80ms用120ms误报率"], .04)
        rows[0]["adv_toy_weight"] = 1.
        self.assertEqual(self.card(rows)["result_row"]["窗口轮数"], 1)

    def test_gap_config_boundaries_and_empty_rewards(self):
        rows = [student(i, action_probe_steps=20, action_history_mae_rad=1.) for i in (3, 4)]
        rows += [student(6), student(7, front_square=False, ppo_samples=0, student_only=dict(episodes=0))]
        d = self.card(rows)["result_row"]
        self.assertEqual(d["窗口轮数"], 1)
        self.assertNotIn("近100轮每探索步净奖励", d)
        self.assertNotIn("动作回放轮次", d)
        rows[-1]["front_square"] = True
        d = self.card(rows)["result_row"]
        self.assertEqual(d["窗口轮数"], 2)
        self.assertNotIn("动作回放轮次", d)

    def test_distill_and_fit_are_not_guidance(self):
        rows = []
        for i in range(3):
            x = student(i+1, k_inputs="full", student_phase="joint", action_risk="action_risk_v1",
                        action_risk_samples=18, action_risk_guided_samples=0, action_risk_pred=.13,
                        action_risk_rate=.10, action_risk_brier=.08, action_risk_base_gain=.01,
                        action_risk_mirror_gain=-.01, mix_i_greedy_episodes=10, mix_i_greedy_goals=4,
                        risk_control_norm_ratio=.6, risk_control_cosine=-.3)
            del x["rl_finetune"]
            rows.append(x)
        card = self.card(rows)
        data = card["result_row"]
        self.assertIn("Action-Risk-Full", card["short_feedback"])
        self.assertIn("直接引导 0 条", card["short_feedback"])
        self.assertEqual(data["近100轮学生局"], 30)
        self.assertEqual(data["近100轮动作风险样本"], 54)
        self.assertEqual(data["近100轮直接引导样本"], 0)
        self.assertAlmostEqual(data["近100轮镜像Brier改善"], -.01)
        self.assertEqual(data["风险控制梯度余弦"], -.3)

    def test_thresholds_and_physics(self):
        x = dict(lead80_threshold=.05, lead80_samples=100, lead80_positives=4, lead80_tp=1, lead80_fp=2,
                 lead80_mean_pred=.06, lead80_p01_tp=4, lead80_p01_fp=10,
                 sole_field_count=5, sole_field_actual=.2, sole_field_pred=.25, sole_field_brier=.12,
                 fork_leg_pairs=1, fork_leg_concordance=0, fork_groups=9, fork_path_pairs=10, fork_path_better=1, fork_path_worse=2,
                 parallel_footholds="path_toy_sole_leg_v2")
        rows = [student(1, **x), student(2, **x), student(3, **x)]
        rows[0]["lead80_threshold"] = .1
        rows[1].update(lead80_samples=500, lead80_tp=0, lead80_fp=0, lead80_positives=10,
                       fork_leg_pairs=9, fork_leg_concordance=1)
        rows[2].update(lead80_p01_tp=60, fork_leg_pairs=0)
        card = self.card(rows)
        d = card["result_row"]
        self.assertIn("K-Footholds-V2", card["feedback"])
        self.assertEqual(d["近100轮预警主阈值腿窗"], 600)
        self.assertEqual(d["近100轮预警主阈值漏报"], 13)
        self.assertAlmostEqual(d["近100轮预警主阈值精确率"], 1/3)
        self.assertAlmostEqual(d["近100轮预警主阈值召回率"], 1/14)
        self.assertEqual(d["近100轮预警1%腿窗"], 500)
        self.assertAlmostEqual(d["近100轮实落足底BSS"], .25)
        self.assertAlmostEqual(d["近100轮分叉整腿排序一致率"], .9)
        self.assertEqual(d["近100轮同点不同弧线抬高后新增"], 6)
        self.assertEqual(d["近100轮物理分叉保留"], 27)
        self.assertAlmostEqual(d["近100轮同点弧线结果改变率"], .3)

    def test_no_alert_is_not_perfect_precision(self):
        d = self.card([student(lead80_threshold=.05, lead80_samples=300, lead80_positives=0,
                              lead80_fp=0, lead80_tp=0)])["result_row"]
        self.assertIsNone(d["近100轮预警主阈值精确率"])
        self.assertIsNone(d["近100轮预警主阈值召回率"])
        self.assertEqual(d["近100轮预警主阈值误报率"], 0.)

    def test_evaluation_bundle_and_refresh(self):
        first = self.card([student()])
        self.assertNotIn("闭环48-memory轮次", first["result_row"])
        (self.root / "student.pt").write_bytes(b"mock")
        (self.root / "distill.sh").touch()
        def fake(cmd, **kwargs):
            def option(k):
                return cmd[cmd.index(k)+1]
            self.assertEqual(cmd[:3], ["bash", "distill.sh", "eval"])
            folder = Path(option("--out"))
            folder.mkdir()
            self.assertNotEqual(Path(cmd[3]), self.root/"student.pt")
            self.assertEqual(Path(cmd[3]).read_bytes(), b"mock")
            report = fixture("--mask-k-input" in cmd)
            (folder/"evaluation.json").write_text(json.dumps(report))
        with patch("toy_monitor.risk_pair.subprocess.run", side_effect=fake) as mock:
            main(["risk-pair", "--run", str(self.root), "--toy-root", str(self.root),
                  "--toys", "48", "--num-envs", "2", "--layouts", "2", "--seed", "424"])
        self.assertEqual(mock.call_count, 2)
        card = self.card()
        d = card["result_row"]
        self.assertEqual(d["闭环48-memory每组局数"], 4)
        self.assertAlmostEqual(d["闭环48-memory碰撞/净前进米差"], .5)
        self.assertAlmostEqual(d["闭环48-memory到达差pp"], -50)
        self.assertIn("碰撞/净前进米 +0.5", card["short_feedback"])
        self.assertNotIn(_risk_run_id(self.root), str(card))
        self.assertNotIn("闭环48-memory轮次", feedback_at([self.source], card["id"], 1)["result_row"])
        (self.root/"metrics.jsonl").write_text(json.dumps(student(seed=9999))+"\n")
        notes = []
        self.assertEqual(_paired_results(self.root, notes), [])
        self.assertTrue(notes)

    def test_mismatched_evaluation_rejected(self):
        f = fixture()
        sha = f["results"][0]["sha256"]
        for path, value in ((("front_square",), False), (("policy_overrides",), {}),
                            (("results", 0, "sha256"), "other"), (("results", 0, "iteration"), 7),
                            (("results", 0, "layouts", 0, "seed"), 777),
                            (("results", 0, "layouts", 0, "control_audit", "teacher_commands"), 1),
                            (("results", 0, "layouts", 1, "faults"), 1)):
            item = x = fixture(True)
            for part in path[:-1]:
                x = x[part]
            x[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                compare(f, item, sha, "memory")


def fixture(masked=False):
    layouts = [dict(seed=i, episodes=2, goals=1 if masked else 2, gentle_goals=0, faults=0, falls=0,
                    events_per_episode=3 if masked else 2, mean_peak_n=90, first_seconds=5, first_dx_m=4,
                    wheel_hard_episodes=1, control_audit=dict(source="student.act", checked_at="before_actuator_delay",
                    control_ticks=23, student_commands=46, teacher_commands=0)) for i in (424, 425)]
    result = dict(iteration=1, k_inputs="concat", sha256=hashlib.sha256(b"mock").hexdigest(), layouts=layouts)
    return dict(mode="student", student_only=True, dr="deploy", vision_dr="v25", eval_full_dr=True,
                mix_i_dr=True, vision_heavy_probability=1, physics_full_probability=1, k_inputs="concat",
                front_square=True, contact_cone="elliptic", vision_seed_mode="layout", toys=48, num_envs=2,
                start_mode="standard", results=[result], policy_mode="override" if masked else "checkpoint",
                policy_overrides={"mask_k_input": "memory"} if masked else {})
