"""The speed curriculum and measurements survive each monitor data path."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from toy_monitor.__main__ import options
from toy_monitor.pace import lines, pace
from toy_monitor.service import Source, feedback_at, view
from toy_monitor.tb import Mirror, _tb_values


def row(step, seed, speed, hz, **changes):
    sample = dict(
        iteration=step, seed=seed, toys=64, gait="trot-precision",
        lab_task="trot-waypoint-c-dr", toy_shapes="rich", fan_fov_deg=112,
        finish_lead_m=.15, precision_weight=.25, precision_reward=.095, imagined_precision_reward=.098,
        teacher_speed=speed, teacher_speed_cap=1., speed_ramp_windows=3,
        speed_start_layout=0, speed_start_mps=.6, adaptive_speed=True,
        gait_hz=hz, stance_duty=.6, pace_mps=.55, pace_cruise_share=.44,
        forward_mps=.485, route_along_mps=.527, route_progress_mps=.49,
        block_decision="collect",
    )
    return {**sample, **changes}


class SpeedDataTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args, _ = options(["--tail", "2"])
        self.src = Source(dict(root=tmp.name, gpu=False, name="test"), self.args)

    def card(self):
        self.src.poll()
        state = view([self.src], self.args, scope="active")
        self.assertTrue(state["hosts"][0]["online"], state["hosts"][0]["warnings"])
        return state["runs"][0]

    def test_current_and_historical_rows_do_not_mix_clocks(self):
        earlier = row(11, 2002, .6, 1.92, block_decision="hold", next_teacher_speed=.8)
        later = row(12, 2003, .8, 2.56, pace_mps=.63, pace_cruise_share=0.)
        data = self.root / "metrics.jsonl"
        data.write_text("".join(json.dumps(s) + "\n" for s in (earlier, later)))
        card = self.card()
        self.assertEqual(card["pace"], pace(later))
        self.assertTrue(card["pace"])
        for k, v in later.items():
            self.assertEqual(card["latest"][k], v)
        self.assertNotIn("next_teacher_speed", card["latest"])
        for k in ("teacher_speed", "teacher_speed_cap", "pace_mps", "pace_cruise_share",
                  "forward_mps", "route_along_mps", "route_progress_mps", "precision_reward",
                  "imagined_precision_reward"):
            self.assertEqual(card["curves"][k], [[11, earlier[k]], [12, later[k]]])
        past = feedback_at([self.src], card["id"], 11)
        self.assertEqual(past["pace"], pace(earlier))
        self.assertEqual(past["latest"]["next_teacher_speed"], .8)
        self.assertNotEqual(past["pace"], card["pace"])
        self.assertEqual(self.src.decisions[str(self.root)][0]["next_teacher_speed"], .8)

    def test_pace_counts_layouts_even_on_hold_and_never_infers_measured_clock(self):
        self.assertFalse(pace({"gait": "trot-precision", "forward_mps": .485}))
        current = row(91, 2003, .8, 2.56)
        self.assertEqual(pace(current)["stages"], [.6, .8, 1.])
        self.assertEqual(pace(current)["remaining"], 3)
        self.assertEqual(pace(dict(current, block_decision="hold"))["remaining"], 2)
        self.assertIsNone(pace(dict(current, seed=2015))["remaining"])
        self.assertIsNone(pace(dict(current, training_phase="model_warmup"))["remaining"])
        self.assertEqual(pace(dict(current, gait="cat-smooth"))["stages"], [.6, .7, .8, .9, 1.])
        at_end = row(94, 2005, .8, 2.56, block_decision="hold", next_teacher_speed=1.)
        report = " ".join(lines(at_end))
        for label in ("当前档 0.80", "下窗切换至 1.00", "沿航向实速 0.527", "X 前速 0.485", "平均指令 0.550"):
            self.assertIn(label, report)

    def test_legacy_gait_indexes_stable(self):
        for code, gait in enumerate(("trot", "cat-smooth", "cat", "trot-precision")):
            self.assertEqual(dict(_tb_values({"gait": gait}))["ToyState/gait"], code)

    @unittest.skipUnless(importlib.util.find_spec("tensorboard"), "optional TensorBoard dependency")
    def test_mirror_round_trip(self):
        mirror = Mirror(self.root)
        sample = row(12, 2003, .8, 2.56)
        try:
            mirror.append("precision", [sample])
        finally:
            mirror.close()
        card = self.card()
        self.assertEqual(card["input"], "TensorBoard")
        for k, v in sample.items():
            if isinstance(v, str):
                self.assertEqual(card["latest"][k], v)
            else:
                self.assertAlmostEqual(card["latest"][k], v, places=6)
        self.assertTrue(card["pace"])
        self.assertAlmostEqual(card["curves"]["pace_mps"][0][1], .55, places=6)
