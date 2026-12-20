import json

from tools.course_report import windows


def test_report_separates_completed_from_open_and_honors_checkpoint():
    rows = [dict(iteration=i, seed=2000 + (i > 2), toys=4, strict_episodes=n,
                 strict_successes=g, strict_window=100, strict_decision=decision)
            for i, n, g, decision in [(1, 20, 0, "collect"), (2, 100, 65, "hold"),
                                      (3, 18, 0, "collect"), (4, 100, 65, "promote")]]
    r = windows(map(json.dumps, rows), through=3, toys=4)
    assert [w["iteration"] for w in r["completed_windows"]] == [2]
    partial = r["open_window"]
    assert partial["strict_rate"] == 0 and partial["final_max"] == .82
    assert partial["more_successes_needed"] == 65 and partial["remaining"] == 82
    assert windows(map(json.dumps, rows), last=1)["open_window"] is None


def test_report_does_not_sum_repeated_contact_totals():
    rows = [dict(iteration=i, seed=2000, toys=8, block_episodes=n, block_decision=decision,
                 block_gate_result="mean_events")
            for i, n, decision in [(1, 13, "collect"), (2, 44, "hold")]]
    r = windows(map(json.dumps, rows))
    assert r["completed_windows"][0]["block_episodes"] == 44
    assert r["open_window"] is None
