"""Real TensorBoard files for both sides of the monitor bridge."""

import importlib.util
import math
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from toy_monitor.tb import Mirror, read_events


@unittest.skipUnless(importlib.util.find_spec("tensorboard"), "optional TensorBoard dependency")
class TensorBoardTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)

    def test_official_loader_and_restart(self):
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )

        directory = self.root / "gpu_3"
        rows = [
            dict(
                iteration=i,
                _wall_time=i + 0.5,
                reward=i * 0.5,
                wm_loss=0.75,
                training_phase="fixed_scan",
                actor_graph="replay",
                strict_episodes=16,
                ignored=math.nan,
                other=None,
                note="text",
            )
            for i in range(5)
        ]
        writer = Mirror(self.root)
        writer.append("gpu_3", rows[2::-1])
        self.assertEqual(read_events(directory, 1)[0]["iteration"], 2)
        writer.close()
        writer = Mirror(self.root)
        writer.append("gpu_3", rows)
        writer.close()
        acc = EventAccumulator(str(directory)).Reload()
        values = acc.Scalars("Toy/Train/reward")
        self.assertEqual([v.step for v in values], list(range(5)))
        self.assertEqual([v.wall_time for v in values], [i + 0.5 for i in range(5)])
        self.assertEqual(acc.Scalars("Toy/Course/strict_episodes")[-1].value, 16)
        self.assertFalse(any("ignored" in t for t in acc.Tags()["scalars"]))
        result = read_events(directory, 10, since=2)
        self.assertEqual([r["iteration"] for r in result], [2, 3, 4])
        self.assertEqual(result[-1]["training_phase"], "fixed_scan")
        self.assertEqual(result[-1]["actor_graph"], "replay")
        self.assertEqual(result[-1]["wm_loss"], 0.75)

    def test_native_scalars_tensor_scalar_and_separate_flush(self):
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        from tensorboard.summary.writer.event_file_writer import EventFileWriter
        from tensorboard.util.tensor_util import make_tensor_proto

        def log(step, tag, **kwargs):
            summary = Summary(value=[Summary.Value(tag=tag, **kwargs)])
            writer.add_event(Event(step=step, wall_time=step + 10.0, summary=summary))
            writer.flush()

        writer = EventFileWriter(str(self.root))
        self.addCleanup(writer.close)
        log(0, "Train/reward", simple_value=0.1)
        log(1, "Train/mean_reward", simple_value=5)
        log(1, "Loss/value_function", tensor=make_tensor_proto(0.25))
        log(1, "Plugin/array", tensor=make_tensor_proto([1.0, 2.0]))
        first = read_events(self.root, 1)[0]
        self.assertEqual(first["reward"], 5)
        self.assertEqual(first["critic_loss"], 0.25)
        self.assertEqual(first["Loss/value_function"], 0.25)
        self.assertNotIn("Plugin/array", first)
        log(1, "Perf/total_fps", simple_value=1000)
        log(1, "Toy/toys", simple_value=16)
        log(1, "Train/mean_reward", simple_value=6)
        new = read_events(self.root, 2, since=1)
        self.assertEqual(len(new), 1)
        self.assertEqual(new[0]["steps_per_s"], 1000)
        self.assertEqual(new[0]["toys"], 16)
        self.assertEqual(new[0]["reward"], 6)

    def test_multiple_blocks_partial_and_bad_checksum(self):
        writer = Mirror(self.root)
        dataset = [
            dict(iteration=i, reward=i, **{f"field{k}": i for k in range(i % 20)}) for i in range(1000)
        ]
        writer.append("g", dataset)
        writer.close()
        run = self.root / "g"
        (file,) = run.glob("events.out.tfevents.*")
        data = file.read_bytes()
        self.assertGreater(len(data), 65536 * 2)
        file.write_bytes(data[:-2])
        self.assertEqual(read_events(run, 1)[0]["iteration"], 998)
        file.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        self.assertEqual(read_events(run, 1)[0]["iteration"], 998)
        file.write_bytes(data)
        self.assertEqual([r["iteration"] for r in read_events(run, 1000)], list(range(1000)))

    def test_distill_native_tags_do_not_mix_student_and_teacher_records(self):
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        from tensorboard.summary.writer.event_file_writer import EventFileWriter

        writer = EventFileWriter(str(self.root))
        self.addCleanup(writer.close)

        def log(step, tag, value):
            summary = Summary(value=[Summary.Value(tag=tag, simple_value=value)])
            writer.add_event(Event(step=step, summary=summary))

        log(1, "train/loss", 42)
        log(2, "train/iteration", 100)
        log(2, "train/toys", 4)
        log(2, "train/window_episodes", 200)
        log(2, "train/teacher_fraction", .25)
        log(2, "teacher_only/episodes", 5)
        log(2, "teacher_only/goals", 3)
        log(2, "train/joint_mae_rad", .125)
        log(2, "train/steps_per_second", 3000)
        log(2, "student_only/episodes", 0)
        writer.flush()
        other, row = read_events(self.root, 2)
        self.assertNotIn("loss", other)
        self.assertEqual(row["iteration"], 2)
        self.assertEqual(row["teacher_fraction"], .25)
        self.assertEqual(row["window_episodes"], 200)
        self.assertEqual(row["steps_per_second"], 3000)
        self.assertEqual(row["joint_mae_rad"], row["train/joint_mae_rad"])
        self.assertEqual(row["student_only"], dict(episodes=0))
        self.assertEqual(row["teacher_only"], dict(episodes=5, goals=3))
        self.assertNotIn("course_decision", row)
        self.assertNotIn("block_episodes", row)
        log(2, "student_only/episodes", 4)
        log(2, "student_only/goals", 3)
        log(2, "student_only/goal_rate", .75)
        writer.flush()
        (row,) = read_events(self.root, 2, since=2)
        self.assertEqual(row["student_only"], dict(episodes=4, goals=3, goal_rate=.75))
        self.assertNotIn("goals", row)
        # Metadata can be flushed before this iteration's first loss or episode.
        log(3, "ToyState/task", 0)
        log(3, "train/toys", 4)
        log(3, "train/teacher_toys", 64)
        log(3, "train/course_max_toys", 80)
        writer.flush()
        (row,) = read_events(self.root, 1)
        self.assertEqual((row["toys"], row["teacher_toys"], row["course_max_toys"]), (4, 64, 80))

    def test_distill_mirror_roundtrip(self):
        writer = Mirror(self.root)
        writer.append("student", [dict(iteration=1, course_decision="pass",
                                        task="toys-distill", curriculum="progressive", profile="paper",
                                        toys=4, teacher_toys=80, course_max_toys=80,
                                        dr_vision_heavy_share=.625, dr_weak_episodes=10,
                                        teacher_only=dict(episodes=4, clean_goals=3),
                                        student_only=dict(episodes=12, clean_goals=6, mean_peak_n=None))])
        writer.close()
        (row,) = read_events(self.root / "student", 1)
        self.assertEqual(row["student_only"], dict(episodes=12, clean_goals=6))
        self.assertEqual(row["teacher_only"], dict(episodes=4, clean_goals=3))
        self.assertEqual(row["profile"], "paper")
        self.assertEqual((row["toys"], row["teacher_toys"], row["course_max_toys"]), (4, 80, 80))
        self.assertEqual((row["dr_vision_heavy_share"], row["dr_weak_episodes"]), (.625, 10))
        self.assertEqual(row["course_decision"], "pass")

    def test_repeated_samples_and_unsafe_keys(self):
        writer = Mirror(self.root)
        self.addCleanup(writer.close)
        for key in ["../escape", ".", "..", "/tmp/stolen", "a/b"]:
            with self.assertRaises(ValueError):
                writer.append(key, [])
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda _: writer.append("e", [{"iteration": 1, "reward": 3}]), range(5)))
        writer.close()
        self.assertEqual(len(read_events(self.root / "e", 8)), 1)

    def test_leg_wheel_and_sector_names_are_distinct(self):
        writer = Mirror(self.root)
        writer.append(
            "g",
            [
                dict(
                    iteration=2,
                    contact_course="progressive",
                    block_decision="promote",
                    per_foot=[3, 7, 8, 1],
                    stance_loaded_per_foot=[1, 0.5, None, 0],
                    wheel_ground_bottom_fz_n=[45, 47],
                    wheel_toy_hit_rate_by_sector=[[0.5, 0, 0, 0.25], [0, 0, 0.125, 0]],
                )
            ],
        )
        writer.close()
        (row,) = read_events(self.root / "g", 1)
        self.assertEqual(row["Toy/Gait/per_foot/FR"], 7)
        self.assertNotIn("Toy/Gait/stance_loaded_per_foot/RL", row)
        self.assertEqual(row["Toy/Wheel/wheel_ground_bottom_fz_n/RR"], 47)
        self.assertEqual(row["Toy/Wheel/wheel_toy_hit_rate_by_sector/RL/rear"], 0.25)
        self.assertEqual(row["Toy/Wheel/wheel_toy_hit_rate_by_sector/RR/front"], 0.125)
        self.assertNotIn("FR", row)
        self.assertNotIn("rear", row)
        self.assertEqual(row["block_decision"], "promote")
        self.assertEqual(row["contact_course"], "progressive")
