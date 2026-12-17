"""Exercise the continuing curriculum using completed episodes only."""

from dataclasses import asdict

import pytest

from qyro_t1.curriculum import ContactCurriculum


def episode(events=2, peak=60.0, goal=True):
    return dict(goal=goal, clean_goal=goal and not events, toy_events=events,
                peak_toy_force_n=peak, dx_m=3.12 if goal else 0.0)


def block(course, rows):
    course.observe(rows)
    return course.finish_rollout(course.started_s + 600, 600)


def test_partial_blocks_serialization_and_classic_compatibility():
    course = ContactCurriculum.restore(None, "progressive")
    assert course.current() == ("continue-16", 16, 2000)
    course.observe([episode()] * 31)
    assert course.finish_rollout(601, 600)["block_decision"] == "collect"
    course.observe([episode()])
    first = course.finish_rollout(601, 600)
    assert first["block_streak"] == 1 and first["block_decision"] == "hold"
    course.observe([episode()] * 12 + [episode(3, 180)] * 88)
    assert course.finish_rollout(1200, 600)["block_decision"] == "collect"
    state = asdict(course)
    with pytest.raises(ValueError, match="match"):
        ContactCurriculum.restore(state, "classic")
    course = ContactCurriculum.restore(state, None)
    result = course.finish_rollout(1201, 600)
    assert result["block_gentle_goal_rate"] == result["block_required_gentle_rate"] == .12
    assert result["block_decision"] == "promote" and result["block_next_toys"] == 24
    assert course.current() == ("continue-24", 24, 2002)
    assert course.metrics()["block_episodes"] == 0
    assert ContactCurriculum.restore(None, None).mode == "progressive"
    classic = ContactCurriculum.restore(None, "classic")
    for _ in range(2):
        assert block(classic, [episode()] * 12 + [episode(3, 180)] * 88)["block_next_toys"] == 16
    for _ in range(2):
        block(classic, [episode()] * 32)
    assert classic.current()[1] == 32


@pytest.mark.parametrize(("rows", "reason"), [
    ([episode(0, 0, False)] * 36 + [episode()] * 64, "goal_rate"),
    ([episode()] * 11 + [episode(3, 60)] * 89, "gentle_rate"),
    ([episode()] * 12 + [episode(4, 60)] * 88, "mean_events"),
    ([episode()] * 12 + [episode(2, 220)] * 88, "mean_peak"),
])
def test_early_gates_reject_missing_progress_or_excessive_impacts(rows, reason):
    course = ContactCurriculum(mode="progressive")
    block(course, [episode()] * 32)
    failed = block(course, rows)
    assert failed["block_gate_result"] == reason
    assert failed["block_streak"] == 0
    assert block(course, [episode()] * 32)["block_next_toys"] == 16


@pytest.mark.parametrize(("gentle", "events"), [(8, 5), (1, 9)])
def test_persistent_high_impact_needs_three_layouts_then_two_for_recovery(gentle, events):
    course = ContactCurriculum(mode="progressive")

    def high_impact():
        return block(course, [episode()] * gentle + [episode(events, 250)] * (100 - gentle))

    assert high_impact()["block_impact_streak"] == 1
    assert block(course, [episode(3, 80)] * 100)["block_impact_streak"] == 0
    for _ in range(2):
        assert high_impact()["block_next_toys"] == 16
    course = ContactCurriculum.restore(asdict(course), "progressive")
    result = high_impact()
    assert result["block_decision"] == "demote" and result["block_next_toys"] == 8
    recovered = [episode()] * 25 + [episode(2, 120)] * 75
    assert block(course, recovered)["block_next_toys"] == 8
    assert block(course, recovered)["block_next_toys"] == 16
    assert course.impact_streak == 0


def test_progressive_gates_reach_original_standard_before_final_level():
    course = ContactCurriculum(mode="progressive")
    for toys, required in [(16, 12), (24, 18), (32, 25), (48, 32), (64, 40), (80, 45), (96, 50)]:
        assert course.current()[1] == toys
        rows = [episode()] * required + [episode(2, 61)] * (100 - required)
        assert block(course, rows)["block_streak"] == 1
        if toys == 96:
            assert block(course, rows[1:] + [episode(3, 60)])["block_gate_result"] == "gentle_rate"
            assert block(course, rows)["block_next_toys"] == 96
        assert block(course, rows)["block_decision"] == "promote"
    for _ in range(2):
        assert block(course, [episode()] * 32)["block_next_toys"] == 112
    for _ in range(2):
        block(course, [episode(0, 0, False)] * 32)
    assert course.current()[1] == 96


def test_original_pass_always_counts_even_with_outliers():
    course = ContactCurriculum(mode="progressive")
    rows = [episode()] * 50 + [episode(20, 1000)] * 15 + [episode(0, 0, False)] * 35
    assert block(course, rows)["block_gate_result"] == "pass"
    assert block(course, rows)["block_next_toys"] == 24


@pytest.mark.parametrize(("events", "peak", "next_toys"), [
    (6, 210, 16), (7, 180, 8), (5, 211, 8), (4, 300, 16),
])
def test_recovery_on_frequent_moderate_hits_or_frequent_hard_hits(events, peak, next_toys):
    course = ContactCurriculum.restore(None, None)
    for _ in range(2):
        assert block(course, [episode(events, peak)] * 32)["block_next_toys"] == 16
    assert block(course, [episode(events, peak)] * 32)["block_next_toys"] == next_toys


def test_frequent_hits_alone_do_not_trigger_recovery():
    course = ContactCurriculum.restore(None, None)
    for rows in ([episode(9, 180, False)] * 36 + [episode(9, 180)] * 64,
                 [episode()] * 10 + [episode(9, 180)] * 90):
        for _ in range(3):
            result = block(course, rows)
            assert result["block_impact_streak"] == 0
            assert result["block_next_toys"] == 16
