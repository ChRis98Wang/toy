# Toy Trot mixed distillation, adapted from ChRis98Wang/forget-me-not eac8f39.
"""Checks for paired, gate-free mixed Trot sampling."""
from collections import Counter
import json
import random
import unittest

from .distill_mix import VERSION, schedule


class MixedScheduleTest(unittest.TestCase):
    spec = dict(start=2276, end=2377, layout0=93)

    def test_handoff_resets_the_scene_and_dr_does_not_depend_on_difficulty(self):
        self.assertEqual(VERSION, "mixed_v1")
        for lo, hi, beta, phase, full, heavy in (
            (0, 10, .25, "early", .25, .30),
            (10, 30, .15, "early", .25, .30),
            (30, 60, .08, "middle", .50, .50),
            (60, 85, .03, "late", .75, .70),
            (85, 101, 0., "late", .75, .70),
        ):
            for offset in range(lo, hi):
                item = schedule(self.spec, 31, 9, 2277 + offset)
                self.assertEqual(item.progress, offset / 100)
                self.assertEqual((item.beta, item.phase, item.full, item.heavy), (beta, phase, full, heavy))
                if offset == lo:
                    self.assertEqual(item.layout_steps, 0)
        # A longer budget must not restore teacher control or rewind the map.
        before = schedule(self.spec, 31, 9, 2377)
        after = schedule(self.spec, 31, 9, 2378)
        self.assertEqual((after.layout, after.layout_steps), (before.layout, before.layout_steps + 1))
        self.assertEqual((after.beta, after.phase, after.progress), (0., "late", 1.))

    def test_layout_sequence_including_short_runs(self):
        for length in (1, 2, 3, 5, 13, 23, 79, 201, 883):
            spec = dict(self.spec, end=2276 + length)
            for cadence in (1, 2, 11, 25, 100):
                with self.subTest(length=length, cadence=cadence):
                    prior = None
                    scenes = []
                    for i in range(2277, spec["end"] + 30):
                        item = schedule(spec, 31, cadence, i)
                        if not item.layout_steps:
                            self.assertEqual(item.layout, 93 + len(scenes))
                            scenes.append(item)
                        else:
                            self.assertLess(item.layout_steps, cadence)
                            self.assertEqual(item.layout_steps, prior.layout_steps + 1)
                            self.assertEqual((item.layout, item.toys, item.beta, item.phase),
                                             (prior.layout, prior.toys, prior.beta, prior.phase))
                        if i == 2277:
                            self.assertEqual(item.beta, .25)
                        if i > spec["end"]:
                            self.assertEqual(item.beta, 0.)
                        prior = item
                    self.assertEqual(len(scenes), len({s.layout for s in scenes}))

    def test_resume_in_arbitrary_order_replays_schedule_and_preserves_global_rng(self):
        before = random.getstate()
        rows = {i: schedule(self.spec, 57, 7, i) for i in range(2277, 2440)}
        restored = json.loads(json.dumps(self.spec))
        for i in reversed(rows):
            self.assertEqual(rows[i], schedule(restored, 57, 7, i))
        self.assertEqual(before, random.getstate())
        self.assertTrue(any(rows[i].toys != schedule(restored, 58, 7, i).toys for i in rows))

    def test_distribution_per_phase(self):
        # One tick per layout so each sample represents one independent map.
        spec = dict(start=0, end=30001, layout0=8)
        samples = {phase: Counter() for phase in ("early", "middle", "late")}
        for i in range(1, spec["end"] + 1):
            item = schedule(spec, 31517, 1, i)
            samples[item.phase][item.toys] += 1
        for phase, expected in (("early", (.30, .35, .20, .10, .05)),
                                ("middle", (.15, .25, .30, .20, .10)),
                                ("late", (.05, .15, .25, .35, .20))):
            counts = samples[phase]
            self.assertEqual(set(counts), {4, 8, 12, 16, 24, 32, 48, 64, 80})
            for group, probability in zip(((4, 8), (12, 16), (24, 32), (48, 64), (80,)), expected):
                for number in group:
                    self.assertAlmostEqual(counts[number] / sum(counts.values()), probability / len(group), delta=.02)

    def test_reject_invalid_arguments(self):
        for spec in (None, {}, dict(self.spec, extra=1), dict(self.spec, start=-1),
                     dict(self.spec, layout0=False), dict(self.spec, end=2276), dict(self.spec, end=2275)):
            with self.assertRaises(ValueError):
                schedule(spec, 31, 9, 2277)
        for args in ((-1, 1, 2277), (1, 0, 2277), (1, 1, 2276), (1, 2.5, 2277), (1, 2, True)):
            with self.assertRaises(ValueError):
                schedule(self.spec, *args)
