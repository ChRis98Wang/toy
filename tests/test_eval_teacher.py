"""No simulator or GPU required for reporting tests."""
import json
from pathlib import Path
import tempfile
import unittest

from tools.eval_teacher import _level, options, summarize


def episode(reason, lane=0, events=0):
    goal = reason == "goal"
    return dict(reason=reason, goal=goal, clean_goal=goal and not events,
                gentle_goal=goal and events <= 2, steps=900, toy_events=events, peak_force_n=50.,
                dx_m=2., x_m=2., remaining_m=1.12, dr_full=bool(lane % 2), phase=0.,
                dr_profile="deploy", execution="fmn", continue_on_contact=True, lane=lane)


class TestEvalTeacher(unittest.TestCase):
    def test_counts_and_truncation(self):
        rows = [episode("goal"), episode("goal", 1, 1), episode("timeout", 2),
                episode("timeout", 3, 3), episode("fault", 4)]
        r = summarize(rows)
        self.assertEqual((r["goal_rate"], r["clean_goal_rate"], r["gentle_goal_rate"]), (.4, .2, .4))
        self.assertEqual((r["timeouts"], r["timeout_no_contact"], r["faults"]), (2, 1, 1))
        self.assertAlmostEqual(r["timeout_mean_gap_m"], 1.12)
        self.assertIsNone(summarize(rows + [episode("truncated")])["goal_rate"])
        self.assertIsNone(summarize(rows[:1])["timeout_mean_gap_m"])

    def test_first_episodes_and_reference(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            a = options(["--checkpoint", __file__, "--layouts", "2", "--out", d, "--full-share", ".2"])
            def backend(pt, toys, seed, n, device, graph, **kw):
                self.assertEqual(kw["full_share"], .2)
                return [dict(episode("goal" if i else "timeout", i), toys=toys, seed=seed) for i in range(n)]
            data = _level(a, 4, a.checkpoint, "abc", backend)
            self.assertEqual(data["summary"]["episodes"], 20)
            self.assertEqual(data["summary"]["goals"], 18)
            self.assertEqual(len((path / "toys-4/episodes.jsonl").read_text().splitlines()), 20)
            ref = json.loads((path / "toys-4/evaluation.json").read_text())
            self.assertEqual(ref["physics_full_probability"], .2)
            self.assertEqual(ref["results"][0]["sha256"], "abc")
            self.assertEqual(sum(r["episodes"] for r in data["groups"] if r["group"] == "dr_full"), 20)
            a.steps = 3
            _level(a, 8, a.checkpoint, "abc", backend)
            self.assertFalse((path / "toys-8/evaluation.json").exists())
            with self.assertRaisesRegex(ValueError, "duplicate"):
                _level(a, 16, a.checkpoint, "abc", lambda *a, **kw: [])


if __name__ == "__main__":
    unittest.main()
