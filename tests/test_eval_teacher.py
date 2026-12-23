"""No simulator or GPU required for reporting tests."""
import json
from pathlib import Path
import tempfile
import unittest

from tools.eval_teacher import _level, options, step_budget, summarize


def episode(reason, lane=0, events=0):
    goal = reason == "goal"
    return dict(reason=reason, goal=goal, clean_goal=goal and not events,
                gentle_goal=goal and events <= 2, steps=900, toy_events=events, peak_force_n=50.,
                dx_m=2., x_m=2., remaining_m=1.12, dr_full=bool(lane % 2), phase=0.,
                dr_profile="deploy", execution="fmn", continue_on_contact=True, lane=lane)


class TestEvalTeacher(unittest.TestCase):
    def test_horizon_is_not_an_early_stop(self):
        for seconds in (18, 20, 22):
            a = options(["--checkpoint", __file__, "--episode-seconds", str(seconds)])
            self.assertEqual((a.steps, a.finish_lead_m, a.fan_fov_deg), (seconds * 50, .15, 112))
        a = options(["--checkpoint", __file__, "--episode-seconds", "22", "--steps", "900",
                     "--finish-lead-m", "0", "--fan-fov-deg", "60"])
        self.assertEqual((a.episode_seconds, a.steps, a.finish_lead_m, a.fan_fov_deg), (22, 900, 0., 60))
        with self.assertRaisesRegex(ValueError, "--steps"):
            step_budget(18, .15, 112, 901, "lab")
        with self.assertRaisesRegex(ValueError, "Isaac Lab"):
            step_budget(20, .15, 112, None, "mjlab")

    def test_goal_and_timeout_diagnostics_are_separate(self):
        rows = [dict(episode("goal"), remaining_m=0., seconds=15., net_forward_mps=.21, last_second_mps=.14)]
        rows.extend(dict(episode("timeout", i), remaining_m=gap, seconds=18., net_forward_mps=.16,
                         last_second_mps=.08) for i, gap in enumerate([.01, .05, .10], 1))
        r = summarize(rows)
        self.assertEqual((r["timeout_gap_lt_5cm"], r["timeout_gap_lt_10cm"]), (1, 2))
        self.assertEqual(r["timeout_median_gap_m"], .05)
        self.assertEqual((r["goal_mean_seconds"], r["goal_mean_net_mps"]), (15., .21))
        self.assertEqual((r["goal_last_second_mps"], r["timeout_last_second_mps"]), (.14, .08))
        self.assertIsNone(summarize(rows[1:])["goal_mean_seconds"])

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
            # Missing sensors are distinct from a foot that made zero landings.
            self.assertIsNone(data["per_foot"]["FL"]["field_landings"])
            self.assertEqual(len((path / "toys-4/episodes.jsonl").read_text().splitlines()), 20)
            ref = json.loads((path / "toys-4/evaluation.json").read_text())
            self.assertEqual(ref["physics_full_probability"], .2)
            self.assertEqual(ref["toy_shapes"], "classic")
            self.assertEqual(ref["contact_cone"], "pyramidal")
            self.assertEqual(ref["results"][0]["sha256"], "abc")
            self.assertEqual((ref["episode_seconds"], ref["finish_lead_m"], ref["fan_fov_deg"]), (18, .15, 112))
            self.assertEqual(sum(r["episodes"] for r in data["groups"] if r["group"] == "dr_full"), 20)
            a.steps = 3
            _level(a, 8, a.checkpoint, "abc", backend)
            self.assertFalse((path / "toys-8/evaluation.json").exists())
            with self.assertRaisesRegex(ValueError, "duplicate"):
                _level(a, 16, a.checkpoint, "abc", lambda *a, **kw: [])

    def test_contact_cone_override_reaches_fmn_reference(self):
        with self.assertRaises(SystemExit):
            options(["--checkpoint", __file__, "--backend", "mjlab", "--contact-cone", "pyramidal"])
        with tempfile.TemporaryDirectory() as d:
            a = options(["--checkpoint", __file__, "--layouts", "2", "--out", d,
                         "--backend", "lab", "--contact-cone", "elliptic"])

            def backend(pt, toys, seed, n, device, graph, **kw):
                self.assertEqual(kw["contact_cone"], "elliptic")
                return [dict(episode("goal", i), toys=toys, seed=seed, trained_contact_cone="pyramidal",
                             contact_cone="elliptic" if toys == 4 or i else "pyramidal") for i in range(n)]

            data = _level(a, 4, a.checkpoint, "abc", backend)
            ref = json.loads((Path(d) / "toys-4/evaluation.json").read_text())
            for report in (data, ref):
                self.assertEqual(report["contact_cone"], "elliptic")
                self.assertEqual(report["trained_contact_cone"], "pyramidal")
            with self.assertRaisesRegex(ValueError, "contact cone"):
                _level(a, 8, a.checkpoint, "abc", backend)
            self.assertFalse((Path(d) / "toys-8/evaluation.json").exists())

    def test_reference_requires_matching_guidance_and_full_horizon(self):
        with tempfile.TemporaryDirectory() as d:
            a = options(["--checkpoint", __file__, "--layouts", "2", "--out", d, "--episode-seconds", "22",
                         "--toy-shapes", "rich"])
            def backend(pt, toys, seed, n, device, graph, **kw):
                self.assertEqual(kw["episode_seconds"], 22)
                self.assertEqual(kw["finish_lead_m"], a.finish_lead_m)
                self.assertEqual(kw["fan_fov_deg"], a.fan_fov_deg)
                self.assertEqual(kw["toy_shapes"], "rich")
                return [dict(episode("goal", i), toys=toys, seed=seed, gait="trot-precision",
                             teacher_speed=1., toy_shapes="rich", adaptive_speed=True, lab_task="trot-waypoint-c-dr")
                        for i in range(n)]
            for toys, lead, fan, steps in [(4, .15, 112, 1100), (6, .15, 112, 900),
                                            (8, 0., 112, 1100), (12, .15, 60, 1100)]:
                a.finish_lead_m, a.fan_fov_deg, a.steps = lead, fan, steps
                _level(a, toys, a.checkpoint, "abc", backend)
                p = Path(d) / f"toys-{toys}/evaluation.json"
                self.assertEqual(p.exists(), toys == 4)
            ref = json.loads((Path(d) / "toys-4/evaluation.json").read_text())
            self.assertEqual((ref["episode_seconds"], ref["teacher_speed"], ref["gait"]), (22, 1., "trot-precision"))
            self.assertEqual(ref["toy_shapes"], "rich")
            self.assertTrue(ref["adaptive_speed"])
            self.assertEqual(ref["lab_task"], "trot-waypoint-c-dr")


if __name__ == "__main__":
    unittest.main()
