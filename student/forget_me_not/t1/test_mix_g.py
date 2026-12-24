"""Sampler-only checks, no simulator or accelerator required."""
import json
import random

import pytest

from .mix_g import MixG, STAGES, WARM_LAYOUTS, WINDOW


def _scores(n, g=0, gentle=0, faults=0):
    return dict(episodes=n, goals=g, gentle_goals=gentle, faults=faults,
                events_per_episode=.25, mean_peak_n=12.)


EMPTY = _scores(0)
DEMO = _scores(100, 99, 90)
GOOD = _scores(300, 285, 250)
BAD = _scores(300, 280, 0)


def _step(course, student=GOOD, teacher=DEMO):
    i = course.iteration + 1
    active = course.current(i)
    return course.advance(i, EMPTY if active.beta == 1 else student, EMPTY if active.beta == 0 else teacher)


def _ready():
    course = MixG(31517, 1, 5)
    for _ in range(WARM_LAYOUTS):
        _step(course)
    return course


def test_warmup_then_earned_promotions_and_permanent_withdrawal():
    course = MixG(317, 2, 10)
    first = {}
    for i in range(1, 180):
        active = course.current(i)
        assert active == course.current(i)
        assert (active.layout, active.layout_steps) == divmod(i-1, 2)
        if i % 2 == 0:
            assert (active.beta, active.toys) == previous
        previous = active.beta, active.toys
        first.setdefault(course.stage, active.layout)
        assert (active.beta, active.full, active.heavy) == STAGES[course.stage][:3]
        assert (active.beta == 1.) == (i <= 2 * WARM_LAYOUTS)
        row = _step(course)
        if row["mix_g_decision"] in ("handoff", "promote"):
            assert i % 2 == 0
            assert row["mix_g_next_stage"] == row["mix_g_stage"] + 1
        if active.beta == 0.:
            assert row["mix_g_gentle_gap"] is None
            assert row["mix_g_teacher_episodes"] == 0
    assert list(first) == [0, 1, 2, 3, 4]
    assert first[1] == WARM_LAYOUTS
    assert all(first[i+1] - first[i] >= 2 * WINDOW for i in (1, 2, 3))
    for _ in range(100):
        assert course.current(course.iteration + 1).beta == 0.
        _step(course, BAD)


def test_zero_gentle_with_good_arrival_cannot_advance_or_stall_at_one_map():
    course = _ready()
    seen = set()
    for _ in range(400):
        active = course.current(course.iteration + 1)
        assert active.beta == (.75 if active.toys in seen else .6)
        seen.add(active.toys)
        row = _step(course, BAD)
        assert row["mix_g_goal_rate"] == 280/300
        assert row["mix_g_gentle_gap"] == .90
        assert row["mix_g_next_stage"] == 1
    assert seen == {4, 8, 12, 16, 24, 32, 48, 64, 80}


def test_same_layout_samples_required_and_faults_clear_streak():
    course = _ready()
    for _ in range(WINDOW):
        _step(course)
    assert course.streak == 1
    for students, teachers in [(GOOD, EMPTY), (EMPTY, DEMO), (_scores(255, 255, 255), DEMO),
                               (GOOD, _scores(63, 62, 61))]:
        assert _step(course, students, teachers)["mix_g_decision"] == "insufficient"
    assert course.window == []
    _step(course)
    assert _step(course, GOOD, _scores(100, 95, 90, 1))["mix_g_decision"] == "fault"
    assert not course.window and course.streak == 0


def test_teacher_gap_blocks_promotion_and_dense_misses_cannot_hide():
    course = _ready()
    for _ in range(WINDOW * 3):
        # Both absolute floors pass, but teacher has a 60 pp gentle advantage.
        _step(course, _scores(300, 291, 90))
    assert course.stage == 1
    for _ in range(2 * WINDOW):
        _step(course)
    assert course.stage == 2
    for _ in range(120):
        toys = course.current(course.iteration + 1).toys
        _step(course, BAD if toys >= 24 else GOOD)
    assert course.stage == 2


def test_resume_mid_map_and_across_boundary_is_deterministic_and_rng_isolated():
    rng = random.getstate()
    course = MixG(31517, 3, 200)
    for i in range(1, 201):
        point = json.loads(json.dumps(course.state_dict()))
        resumed = MixG(31517, 3, 200, state=point)
        assert resumed.current(i) == course.current(i)
        student = BAD if 11 <= i <= 24 else GOOD
        assert _step(resumed, student) == _step(course, student)
        assert resumed.state_dict() == course.state_dict()
        assert point["iteration"] == i - 1
    assert random.getstate() == rng
    assert course.stage == 4


def test_invalid_reports_and_resume_mismatch():
    course = _ready()
    before = course.state_dict()
    with pytest.raises(ValueError):
        _step(course, _scores(30, 22, 23))
    assert before == course.state_dict()
    with pytest.raises(ValueError):
        course.current(course.iteration)
    for patch in (dict(version="legacy"), dict(seed=9), dict(stage=8), dict(window=[[80, 2, 0, 0, 0]]),
                  dict(student=[1, 0, 0, 0]), dict(streak=-1)):
        with pytest.raises(ValueError):
            MixG(31517, 1, 5, dict(before, **patch))


def test_autonomous_only_never_reintroduces_teacher_and_cannot_switch_on_resume():
    course = MixG(9, 3, 200, autonomous_only=True)
    for _ in range(100):
        active = course.current(course.iteration + 1)
        assert (active.beta, active.full, active.heavy) == (0., .75, .70)
        _step(course, BAD)
    saved = course.state_dict()
    assert MixG(9, 3, 200, saved, autonomous_only=True).current(101) == course.current(101)
    with pytest.raises(ValueError):
        MixG(9, 3, 200, saved)


@pytest.mark.parametrize("events,peak", [(4., 10.), (.1, 150.)])
def test_excessive_impacts_block_handoff_without_zero_teacher_division(events, peak):
    course = _ready()
    for _ in range(2 * WINDOW):
        row = _step(course, dict(GOOD, events_per_episode=events, mean_peak_n=peak),
                    dict(DEMO, events_per_episode=0., mean_peak_n=0.))
        assert row["mix_g_event_ratio"] == pytest.approx(1 + events)
        assert row["mix_g_peak_gap_n"] == pytest.approx(peak)
    assert course.stage == 1
    assert course.hard


def test_impacts_use_episode_counts_not_iteration_means():
    course = MixG(9, 2, 50)
    for _ in range(2 * WARM_LAYOUTS):
        _step(course)
    teacher = dict(DEMO, events_per_episode=1., mean_peak_n=25.)
    _step(course, dict(GOOD, events_per_episode=1., mean_peak_n=60.), teacher)
    row = _step(course, dict(_scores(100), events_per_episode=5., mean_peak_n=100.), teacher)
    assert row["mix_g_event_ratio"] == pytest.approx(1.5)
    assert row["mix_g_peak_gap_n"] == pytest.approx(45.)


def test_failed_student_reset_boost_is_bounded():
    import torch
    from .mix_g import reset_assist

    draw = torch.tensor([.55, .67, .67, .8])
    failed = torch.tensor([False, False, True, True])
    assert reset_assist(draw, .60, failed).tolist() == [True, False, True, False]
    assert reset_assist(draw, .75, failed).tolist() == [True, True, True, False]
    assert reset_assist(draw, 1., failed).all()
    assert not reset_assist(draw, 0., failed).any()

def test_missing_impact_stats_cannot_promote():
    course = _ready()
    for _ in range(2 * WINDOW):
        row = _step(course, dict(GOOD, mean_peak_n=None))
        assert row["mix_g_decision"] == "insufficient"
    assert course.stage == 1
