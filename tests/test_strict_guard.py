"""The early strict guard only suppresses negative curriculum votes."""

import torch

from tools.strict_course import StrictCourse


def _rollout(course, goals, *, allow_demote=False, count=20):
    done = torch.ones(1, count, dtype=torch.bool)
    return course.observe(
        dict(done=done, s=(torch.zeros(1, count, 3),)),
        dict(goal=torch.arange(count)[None] < goals, toy_termination=torch.zeros_like(done)),
        allow_demote=allow_demote,
    )


def test_guard_keeps_layout_rotation_and_requires_two_new_low_votes():
    course = StrictCourse(window=20, streak=-1, mode="progressive")
    for layout in range(1, 4):
        row = _rollout(course, 4)
        assert row["strict_demote_guard"] and row["strict_demotion_reason"] == "low_goal"
        assert row["strict_streak"] == 0 and row["strict_decision"] == "hold"
        assert course.stage() == ("strict-16", 16, 2000 + layout)
    row = _rollout(course, 4, allow_demote=True)
    assert not row["strict_demote_guard"] and row["strict_streak"] == -1
    assert row["strict_decision"] == "hold"
    row = _rollout(course, 4, allow_demote=True)
    assert row["strict_decision"] == "demote" and row["strict_next_toys"] == 12


def test_guard_preserves_positive_votes_and_only_flags_complete_low_windows():
    course = StrictCourse(window=20)
    row = _rollout(course, 0, count=10)
    assert row["strict_decision"] == "collect" and row["strict_demotion_reason"] is None
    row = _rollout(course, 5, count=10)
    assert row["strict_success_rate"] == .25 and row["strict_demotion_reason"] is None
    assert _rollout(course, 13)["strict_streak"] == 1
    row = _rollout(course, 13)
    assert row["strict_demote_guard"] and row["strict_decision"] == "promote"
    assert row["strict_next_toys"] == 32
