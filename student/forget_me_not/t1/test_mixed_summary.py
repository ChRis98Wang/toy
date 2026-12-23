"""The mixed report counts terminal episodes, never planned layouts or teacher steps."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tools.mixed_student_summary import main, read_rows, summarize


def line(iteration, toys, n=4):
    return json.dumps(dict(
        iteration=iteration, toys=toys, teacher_toys=80, next_toys=48,
        curriculum="mixed", mixed_variant="B",
        student_only=dict(episodes=n, goals=n-1, clean_goals=0, gentle_goals=1,
                          timeouts=1, events_per_episode=n, mean_peak_n=10*n),
        teacher_only=dict(episodes=1, goals=1, clean_goals=1, gentle_goals=1,
                          timeouts=0, events_per_episode=0, mean_peak_n=0),
        dr_full_episodes=1, dr_full_goals=0, dr_full_gentle_goals=0, dr_full_timeouts=1,
        dr_weak_episodes=n-1, dr_weak_goals=n-1, dr_weak_gentle_goals=1, dr_weak_timeouts=0,
    )) + "\n"


class MixedSummaryTest(unittest.TestCase):
    def test_weight_by_episodes_and_keep_dr_and_controller_separate(self):
        totals = summarize(read_rows([line(1, 4), line(2, 8), line(3, 4, 6)]))
        self.assertEqual({key[1] for key in totals}, {4, 8})
        student = totals["B", 4, "student"]
        self.assertEqual(student["episodes"], 10)
        self.assertEqual(student["goals"], .8)
        self.assertEqual(student["gentle_goals"], .2)
        self.assertEqual(student["events_per_episode"], 5.2)
        self.assertEqual(student["mean_peak_n"], 52)
        self.assertEqual(totals["B", 4, "teacher"]["clean_goals"], 1)
        self.assertEqual(totals["B", 4, "student/full"]["timeouts"], 1)
        self.assertIsNone(totals["B", 4, "student/full"]["clean_goals"])
        self.assertEqual(totals["B", 4, "student/weak"]["gentle_goals"], .25)
        self.assertIsNone(totals["B", 4, "student/weak"]["mean_peak_n"])

    def test_restart_drops_stale_tail_and_skips_partial_write(self):
        rows = read_rows(['{"curriculum":"progressive"}\n', line(2, 4), line(3, 8),
                          line(4, 12), line(3, 32), '{"iteration":'])
        self.assertEqual([row[2] for row in rows], [4, 32])
        with self.assertRaises(json.JSONDecodeError):
            read_rows(["bad data\n"])

    def test_last_and_no_completed_episodes(self):
        with tempfile.TemporaryDirectory() as run, redirect_stdout(io.StringIO()) as out:
            path = Path(run) / "metrics.jsonl"
            empty = dict(curriculum="mixed", mixed_variant="B", toys=24, iteration=2,
                         student_only=dict(episodes=0), teacher_only=dict(episodes=0))
            path.write_text(line(1, 4) + json.dumps(empty), encoding="utf-8")
            main([run, "--last", "1"])
            self.assertIn("No completed episodes", out.getvalue())
            main([str(path)])
            self.assertIn("student/full", out.getvalue())
            self.assertIn("75.00%", out.getvalue())
