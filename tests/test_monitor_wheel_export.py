"""Toy experiment identities and wheel diagnostics must survive both log formats."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from toy_monitor.__main__ import options
from toy_monitor.feedback import export_snapshot
from toy_monitor.service import Source, feedback_at, view
from toy_monitor.tb import Mirror, _tb_values, read_events


_K = (("concat", "Mix K-Concat"), ("map-concat", "Mix K-Map-Concat"), ("wheel-risk", "Mix K-Wheel-Risk"))


class WheelExportTest(unittest.TestCase):
    def setUp(self):
        data = tempfile.TemporaryDirectory()
        self.addCleanup(data.cleanup)
        self.root = Path(data.name)
        self.args, _ = options(["--tail", "10"])
        self.src = Source(dict(root=str(self.root), name="sim", gpu=False), self.args)

    def cards(self):
        self.src.poll()
        state = view([self.src], self.args, scope="active")
        self.assertTrue(state["hosts"][0]["online"], state["hosts"][0]["warnings"])
        return state["runs"]

    def test_json_and_historical_cutoff(self):
        common = dict(task="toys-distill", mixed_variant="K", curriculum="mixed", student_phase="joint",
                      risk_map_mode="anchored", risk_field_mode="future", contact_cone="elliptic",
                      action_profile="spatial_actor", teacher_iteration=22408, mix_i_greedy_episodes=5,
                      mix_i_greedy_goals=2, risk_field_loss=.32, risk_field_brier=.08,
                      teacher_path="/private/model", source="secret_source")
        rows = [dict(common, iteration=i, k_inputs=mode) for i, (mode, _) in enumerate(_K, 1)]
        rows[0].update(ppo_samples=0, mix_i_cost_rear_contact=0.)
        rows[-1].update(wheel_field_loss=.25, wheel_field_brier=.0625,
                        mix_i_cost_rear_contact=.012, mix_i_cost_impact_hard=.009, mix_i_cost_impact_excess=.005)
        (self.root / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        card, = self.cards()
        self.assertEqual(card["latest"]["rolling_episodes"], 5)
        self.assertEqual(card["curves"]["wheel_field_brier"][-1], [3, .0625])
        self.assertEqual(card["latest"]["wheel_field_loss"], .25)
        for step, (mode, name) in enumerate(_K, 1):
            item = feedback_at([self.src], card["id"], step)
            result = item["result_row"]
            self.assertEqual(result["实验 ID"], card["id"])
            self.assertIn(card["id"], item["feedback"])
            self.assertEqual(result["实验/课程"], name)
            self.assertEqual(result["K 输入"], mode)
            self.assertEqual(result["回合数"], 5)
            self.assertEqual(result["末轮风险图 Brier"], .08)
            self.assertEqual(result["末轮后轮总成风险图 Brier"], .0625 if step == 3 else None)
            self.assertEqual("后轮总成风险图" in item["feedback"], step == 3)
            self.assertEqual(result["末轮 PPO 后部接触代价"], .012 if step == 3 else None)
        result = card["result_row"]
        self.assertEqual(result["日志格式"], "Toy JSONL")
        self.assertEqual(result["教师轮次"], 22408)
        self.assertEqual(result["接触锥"], "elliptic")
        self.assertEqual(result["末轮后轮总成风险图损失"], .25)
        self.assertEqual(result["末轮 PPO 后部接触代价"], .012)
        self.assertIsNone(result["首程后轮总成重碰率(%)"])
        self.assertIn("后轮总成接触代价 0.012", card["feedback"])
        for private in ("secret_source", "/private", str(self.root)):
            self.assertNotIn(private, str(result) + card["feedback"])

    def test_first_traversal_metrics_are_separate(self):
        row = dict(iteration=23, task="toys-distill", mixed_variant="K", k_inputs="wheel-risk",
                   wheel_assembly_hard_episodes=2, wheel_assembly_hard_rate=.25,
                   wheel_hard_episodes=0, wheel_hard_rate=0., rear_hard_episodes=3, rear_hard_rate=.375)
        report = export_snapshot({}, [row])
        self.assertEqual(report["result_row"]["首程后轮总成重碰率(%)"], 25.)
        self.assertEqual(report["result_row"]["首程轮胎重碰回合数"], 0)
        self.assertIn("后腿重碰率 37.50%", report["feedback"])
        self.assertIsNone(report["result_row"]["回合数"])

    def test_duplicate_names_distinct_ids_and_teacher_fields(self):
        for index, stage in enumerate(("strict", "continue")):
            root = self.root / stage / "train"
            root.mkdir(parents=True)
            row = dict(iteration=84, gait="trot-precision", lab_task="trot-waypoint-c-dr", dr_profile="deploy",
                       actor_lr=.0001, field_landings=index, field_precise_rate=.75, field_target_error_cm=2.3,
                       net_forward_mps=.22)
            if index == 0:
                row.update(strict_episodes=12, strict_success_rate=.5)
            else:
                row.update(block_episodes=4, block_goal_rate=.75, block_gentle_goal_rate=.5)
            (root / "metrics.jsonl").write_text(json.dumps(row) + "\n")
        runs = self.cards()
        self.assertEqual(len(runs), 2)
        self.assertEqual(len({r["result_row"]["实验 ID"] for r in runs}), 2)
        for card in runs:
            result = card["result_row"]
            self.assertEqual(result["任务"], "train")
            self.assertEqual(result["实验 ID"], card["id"])
            self.assertIn(card["id"], card["feedback"])
            self.assertEqual(result["步态"], "trot-precision")
            self.assertEqual(result["末轮净速(m/s)"], .22)
            self.assertEqual(result["末轮实际学习率"], .0001)
            self.assertEqual(result["末轮精准落足率(%)"], None if result["回合口径"] == "严格窗" else 75.)
            self.assertIsNone(result["末轮后轮总成风险图损失"])

    @unittest.skipUnless(find_spec("tensorboard"), "optional TensorBoard dependency")
    def test_native_and_mirror_enum_order_and_wheel_metrics(self):
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        from tensorboard.summary.writer.event_file_writer import EventFileWriter

        self.assertEqual(dict(_tb_values({"k_inputs": "memory"}))["ToyState/k_inputs"], 6)
        writer = EventFileWriter(str(self.root))
        self.addCleanup(writer.close)
        for code, (mode, name) in enumerate(_K, 7):
            tags = {"ToyState/mixed_variant": 6, "ToyState/k_inputs": code, "ToyState/student_phase": 2}
            if code == 9:
                tags.update({"train/wheel_field_loss": .125, "train/wheel_field_brier": .0625})
            summary = Summary(value=[Summary.Value(tag=key, simple_value=value) for key, value in tags.items()])
            writer.add_event(Event(step=code, summary=summary))
            writer.flush()
            card, = self.cards()
            self.assertEqual(card["result_row"]["实验/课程"], name)
            self.assertEqual(card["latest"]["k_inputs"], mode)
            self.assertEqual(card["result_row"]["日志格式"], "TensorBoard")
            self.assertEqual(dict(_tb_values({"k_inputs": mode}))["ToyState/k_inputs"], code)
        self.assertEqual(card["result_row"]["末轮后轮总成风险图损失"], .125)
        self.assertEqual(card["curves"]["wheel_field_brier"][-1], [9, .0625])
        mirror = Mirror(self.root)
        mirror.append("copy", [card["latest"]])
        mirror.close()
        mirrored, = read_events(self.root / "copy", 1)
        self.assertEqual(mirrored["ToyState/mixed_variant"], 7)
        self.assertEqual(mirrored["k_inputs"], "wheel-risk")
        self.assertEqual(mirrored["wheel_field_loss"], .125)
