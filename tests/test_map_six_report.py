"""Exercise the six-arm registry without Lab or a GPU."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.map_six_report import publish


class SixReportTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def write(self, trial, arm, step=2400, **updates):
        folder = self.out / f"{trial}-{arm}"
        folder.mkdir(exist_ok=True)
        i = {"legacy": 0, "anchored": 1, "anchored-no-rank": 2, "single-lock": 1,
             "single-lock-fade": 2, "anchored-fade": 2}[arm]
        summary = dict(episodes=10, goals=6+i, gentle_goals=i, falls=3-i, wheel_hard_episodes=8-i,
                       mean_peak_n=100-3*i, events_per_episode=9-i)
        # Reverse the order in one arm. The first layout improves and the other ties.
        pairs = [dict(seed=12+j, observed_peak_n=20-i+j, observed_events=10-i if j == 0 else 1)
                 for j in range(2)][::(-1 if i == 1 else 1)]
        r = dict(trial=trial, through=step, arm=arm, policy="fixed-budget", seed=12, num_envs=5, layouts=2,
                 code="same", original_checkpoint=trial, source=trial, gpu=i, screen_passed=False,
                 current={n: summary for n in (16, 24, 48, 80)}, by_layout={n: pairs for n in (16, 24, 48, 80)})
        r.update(updates)
        (folder / f"timeline-{step}.html").touch()
        (folder / f"timeline-{step}.json").write_text(json.dumps(r))

    def read(self, suite="map"):
        publish(self.out, suite)
        self.html = (self.out / "index.html").read_text()
        with (self.out / "comparisons.csv").open() as stream:
            return list(csv.DictReader(stream))

    def test_missing_and_initial(self):
        self.assertEqual(self.read(), [])
        for arm in ("legacy", "anchored", "anchored-no-rank"):
            self.write("E", arm, 1800)
        self.write("E", "legacy")
        self.write("I", "anchored")
        self.assertEqual(self.read(), [])
        self.assertIn("E-anchored/timeline-1800.html", self.html)
        self.assertIn("GPU 0 · 未通过", self.html)

    def test_matched(self):
        for trial in ("E", "I"):
            for arm in ("legacy", "anchored", "anchored-no-rank"):
                self.write(trial, arm)
        rows = self.read()
        self.assertEqual(len(rows), 16)
        self.assertEqual({(r["arm"], r["reference"]) for r in rows},
                         {("anchored", "legacy"), ("anchored-no-rank", "anchored")})
        for r in rows:
            self.assertEqual(r["paired_wins"], "1")
            self.assertEqual(float(r["events_per_episode"]), -1)
            self.assertEqual(float(r["mean_peak_n"]), -3)
            self.assertAlmostEqual(float(r["wheel_hard_rate"]), -.1)
            self.assertAlmostEqual(float(r["goal_rate"]), .1)
        with ProcessPoolExecutor(max_workers=2) as pool:
            list(pool.map(publish, [self.out] * 4))
        with (self.out / "comparisons.csv").open() as stream:
            self.assertEqual(rows, list(csv.DictReader(stream)))

    def test_reject_mismatch(self):
        self.write("I", "legacy")
        for k, bad in dict(policy="screened", original_checkpoint="wrong", code="other", seed=13,
                           layouts=1, num_envs=10, source="wrong").items():
            with self.subTest(k=k):
                self.write("I", "anchored", **{k: bad})
                self.assertEqual(self.read(), [])
                self.assertIn(k, self.html)

    def test_fade_pairs_never_mix_trials_or_locks(self):
        from tools.map_six_design import FADE_SLOTS
        for gpu, (trial, arm) in FADE_SLOTS.items():
            self.write(trial, arm, suite="fade", gpu=gpu)
        records = self.read("fade")
        self.assertEqual(len(records), 16)
        self.assertIn("E-anchored/timeline-2400.html", self.html)
        self.assertTrue(all(r["trial"] == "I" for r in records))
        self.assertEqual({(r["arm"], r["reference"]) for r in records}, {
            ("single-lock-fade", "single-lock"), ("anchored-fade", "anchored"),
            ("single-lock", "legacy"), ("anchored", "legacy")})
        self.write("I", "single-lock-fade", suite="fade", gpu=4, original_checkpoint="other")
        self.assertEqual(len(self.read("fade")), 12)
        self.assertIn("original_checkpoint", self.html)

    def test_partial(self):
        self.write("E", "legacy")
        self.write("E", "anchored", by_layout={})
        self.assertTrue(all(not r["paired_wins"] for r in self.read()))
        path = self.out / "E-anchored/timeline-2400.json"
        data = json.loads(path.read_text())
        del data["current"]["24"]
        path.write_text(json.dumps(data))
        self.assertEqual(len(self.read()), 3)
        path.write_text("{")
        self.assertEqual(self.read(), [])
        self.assertIn("记录异常", self.html)
