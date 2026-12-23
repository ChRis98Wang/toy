"""Distinguish a frozen FMN teacher from a live speed curriculum."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from toy_monitor.__main__ import options
from toy_monitor.service import Source, feedback_at, view
from toy_monitor.tb import Mirror, read_events


def student(i, **fields):
    return dict(dict(
        iteration=i, task="toys-distill", curriculum="progressive", teacher_iteration=14247,
        teacher_toys=64, toys=4, gait="trot-precision", gait_hz=3.2, stance_duty=.6,
        teacher_speed=1., adaptive_speed=True, teacher_fraction=.125,
        student_forward_mps=.38, teacher_forward_mps=.485, delta_weight=.3, delta_pairs=123,
        delta_mae_rad=.018, delta_loss=.05, foothold_weight=.01, foothold_labels=142,
        foothold_plan_error_cm=2.1, foothold_loss=.04,
        student_only=dict(episodes=8, goals=5, gentle_goals=3),
    ), **fields)


class StudentSpeedTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args, _ = options(["--tail", "5"])
        self.src = Source(dict(root=tmp.name, gpu=False, name="test"), self.args)

    def card(self):
        self.src.poll()
        state = view([self.src], self.args, scope="student")
        self.assertTrue(state["hosts"][0]["online"], state["hosts"][0]["warnings"])
        card, = state["runs"]
        self.assertEqual(card["pace"], {})
        self.assertNotIn("速度课程", card["feedback"])
        self.assertIn("冻结教师", card["feedback"])
        return card

    def test_frozen_teacher_and_measured_speeds_remain_separate(self):
        before = student(10, gait="cat-smooth", gait_hz=.86, teacher_speed=.2, adaptive_speed=False,
                         student_forward_mps=0., teacher_forward_mps=None, delta_pairs=0, foothold_labels=0)
        now = student(11)
        (self.root / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (before, now)))
        card = self.card()
        for key, value in now.items():
            self.assertEqual(card["latest"][key], value)
        self.assertEqual(card["latest"]["rolling_episodes"], 8)
        for key in ("student_forward_mps", "teacher_forward_mps", "teacher_speed", "delta_mae_rad",
                    "delta_loss", "foothold_plan_error_cm", "foothold_loss", "foothold_labels"):
            self.assertEqual(card["curves"][key][-1], [11, now[key]])
        for text in ("trot-precision", "档位 1.00 m/s", "步频 3.20 Hz", "自适应指令",
                     "纯学生 0.38", "教师实控 0.485", "动作增量 MAE rad 0.018",
                     "计划偏移误差 cm 2.1", "有效标签 142"):
            self.assertIn(text, card["feedback"])
        past = feedback_at([self.src], card["id"], 10)
        self.assertEqual(past["pace"], {})
        self.assertIn("cat-smooth", past["feedback"])
        self.assertIn("固定指令", past["feedback"])
        self.assertIn("纯学生 0", past["feedback"])
        self.assertNotIn("教师实控 0.485", past["feedback"])
        self.assertNotIn("计划偏移误差", past["feedback"])
        self.assertNotIn("动作增量 MAE", past["feedback"])

    @unittest.skipUnless(find_spec("tensorboard"), "optional TensorBoard dependency")
    def test_fmn_native_gait_enum(self):
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        from tensorboard.summary.writer.event_file_writer import EventFileWriter

        writer = EventFileWriter(str(self.root))
        try:
            for i in range(2):
                # FMN emits one tag per event. Reverse scans encounter gait first.
                for tag, number in (("train/teacher_speed", 1.), ("ToyState/task", 0),
                                    ("train/teacher_forward_mps", .485), ("train/student_forward_mps", .38),
                                    ("train/foothold_plan_error_cm", 2.1), ("ToyState/gait", i)):
                    values = [Summary.Value(tag=tag, simple_value=number)]
                    writer.add_event(Event(step=i+1, summary=Summary(value=values)))
        finally:
            writer.close()
        card = self.card()
        self.assertEqual(card["input"], "TensorBoard")
        self.assertIn("trot-precision", card["feedback"])
        self.assertAlmostEqual(card["latest"]["student_forward_mps"], .38, places=6)
        self.assertAlmostEqual(card["latest"]["foothold_plan_error_cm"], 2.1, places=6)
        self.assertEqual([row["gait"] for row in read_events(self.root, 2)], ["cat-smooth", "trot-precision"])

    @unittest.skipUnless(find_spec("tensorboard"), "optional TensorBoard dependency")
    def test_student_mirror_keeps_toy_gait_indexes(self):
        mirror = Mirror(self.root)
        try:
            mirror.append("students", [student(1, gait="cat-smooth"), student(2)])
        finally:
            mirror.close()
        rows = read_events(self.root / "students", 2)
        self.assertEqual([row["ToyState/gait"] for row in rows], [1, 3])
        self.assertEqual([row["gait"] for row in rows], ["cat-smooth", "trot-precision"])
        self.assertEqual(self.card()["latest"]["gait"], "trot-precision")
