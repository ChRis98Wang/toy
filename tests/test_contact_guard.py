"""Warm-up discards demotion votes but still evaluates every layout."""

from dataclasses import asdict

import pytest

from qyro_t1.curriculum import ContactCurriculum


def layout(course, goal, events, *, guard):
    row = dict(goal=goal, clean_goal=goal and not events, toy_events=events,
               peak_toy_force_n=240 if events else 0, dx_m=3.12 if goal else 0)
    course.observe([row] * 32)
    return course.finish_rollout(course.started_s + 600, 600, allow_demote=not guard)


@pytest.mark.parametrize("goal,events,reason,required", [
    (False, 0, "low_goal", 2),
    (True, 5, "high_impact", 3),
])
def test_guarded_failures_do_not_count_towards_next_demotion(goal, events, reason, required):
    course = ContactCurriculum.restore(None, "progressive")
    for index in range(4):
        result = layout(course, goal, events, guard=True)
        assert result["block_demote_guard"] and result["block_demotion_reason"] == reason
        assert result["block_streak"] == result["block_impact_streak"] == 0
        assert result["block_decision"] == "hold"
        assert course.current() == ("continue-16", 16, 2001 + index)
    course = ContactCurriculum.restore(asdict(course), None)
    for i in range(1, required + 1):
        result = layout(course, goal, events, guard=False)
        assert not result["block_demote_guard"] and result["block_demotion_reason"] == reason
        assert result["block_decision"] == ("demote" if i == required else "hold")
    assert course.current()[1] == 8


@pytest.mark.parametrize("mode,next_toys", [("classic", 32), ("progressive", 24)])
def test_guard_permits_promotion_and_does_not_vote_on_partial_blocks(mode, next_toys):
    course = ContactCurriculum.restore(None, mode)
    assert layout(course, True, 0, guard=True)["block_streak"] == 1
    partial = course.finish_rollout(601, 600, allow_demote=False)
    assert partial["block_decision"] == "collect" and partial["block_demotion_reason"] is None
    result = layout(course, True, 0, guard=True)
    assert result["block_decision"] == "promote" and result["block_demotion_reason"] is None
    assert result["block_next_toys"] == next_toys
