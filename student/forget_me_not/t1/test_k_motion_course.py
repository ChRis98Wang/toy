"""CPU-only schedule, responsibility and checkpoint checks for K-Motion."""
from copy import deepcopy

import pytest

from .k_motion_course import MotionCourse
from .mix_i import MixI


def _evidence(episodes=100, goals=85, falls=5, outside=10, faults=0):
    greedy = dict(episodes=episodes, goals=goals, falls=falls, outside=outside, faults=faults)
    return dict(goals=0, domain={"mix_i_greedy_" + k: v for k, v in greedy.items()})


GOOD = _evidence()
BAD = _evidence(goals=30, falls=25, outside=45)


def _run(course, end, score=GOOD):
    result = None
    for i in range(course.iteration + 1, end + 1):
        data = score(course.current(i).toys) if callable(score) else score
        result = course.advance(i, data, {})
    return result


def test_motion_does_not_ease_randomization_or_let_dense_failures_control_teacher():
    course = MotionCourse(101, 25, 50000)
    stable = MixI(101, 25, 50000, k_scratch=True, stable_k=True)
    packs = []
    for i in range(1, 3901):
        a = course.current(i)
        b = stable.current(i)
        assert (a.full, a.heavy, a.layout, a.layout_steps) == (b.full, b.heavy, b.layout, b.layout_steps)
        assert a.beta == b.beta
        stable.advance(i, {}, {})
        if a.layout_steps == 0:
            if a.layout % 12 == 0:
                packs.append([])
            packs[-1].append(a.toys)
        course.advance(i, BAD if a.toys >= 48 else GOOD, {})
    assert all(set(p) == {4, 8, 12} for p in packs[:5])
    assert all(set(p) == {4, 8, 12, 16, 24, 32} for p in packs[5:10])
    assert all(set(p) == {4, 8, 12, 16, 24, 32, 48, 64, 80}
               and sum(t >= 48 for t in p) == 6 for p in packs[10:])
    assert course.imitation_scale(3901) == pytest.approx(.525)


def test_motion_requires_whole_student_windows_and_recovers():
    course = MotionCourse(17, 25, 50000)
    # Perfect teacher, PPO and combined counts cannot rescue a weak deterministic policy.
    perfect = dict(episodes=100, goals=100, falls=0, outside=0, faults=0)
    misleading = dict(**perfect, domain={**BAD["domain"], "mix_i_ppo_goals": 100})
    for i in range(1, 3001):
        course.advance(i, misleading, perfect)
    assert course.current(3001).beta == .3 and course.imitation_scale(3001) == 1.
    _run(course, 3300)
    assert course.current(3301).beta == .3
    _run(course, 3600, _evidence(1, 1, 0, 0))
    assert course.streak == 0
    assert _run(course, 4200)["motion_decision"] == "promote"
    assert course.current(4201).beta == .1
    _run(course, 5700)
    assert course.current(5701).beta == 0.
    _run(course, 8100)
    assert _run(course, 8400, BAD)["motion_decision"] == "weak"
    frozen = course.imitation_scale(8401)
    _run(course, 8699, BAD)
    assert course.imitation_scale(8700) == frozen
    assert _run(course, 8700, BAD)["motion_decision"] == "recover"
    assert course.current(8701).beta == .1 and course.imitation_scale(8701) > frozen
    _run(course, 9300, BAD)
    assert course.current(9301).beta == .3
    _run(course, 9550, BAD)
    assert course.imitation_scale(9551) == 1.


def test_motion_faults_and_separate_medium_gate():
    c = MotionCourse(7, 25, 50000)
    _run(c, 1500)
    assert _run(c, 3000, lambda t: BAD if t >= 16 else GOOD)["motion_decision"] == "hold"
    # The downgrade check protects basic control on previously learned low maps.
    assert c.stage == 1
    noisy = _evidence(goals=84, faults=1)
    assert _run(c, 3300, noisy)["motion_decision"] == "invalid"
    assert c.stage == 1
    assert _run(c, 3600, {})["motion_decision"] == "invalid"
    assert _run(c, 4200)["motion_decision"] == "promote"


def test_motion_resume_partial_and_last_controlled_layout():
    c = MotionCourse(89, 25, 50000)
    for i in (1, 499, 500, 1034, 1499, 1500, 1501, 2217, 3000, 3015, 4199):
        _run(c, i)
        saved = c.state_dict()
        restored = MotionCourse(89, 25, 50000, saved)
        assert c.current(i + 1) == restored.current(i + 1)
        assert c.last == restored.last
        assert restored.imitation_scale(i + 1) == c.imitation_scale(i + 1)
        assert _run(c, i + 1) == _run(restored, i + 1)
        assert restored.state_dict() == c.state_dict()
        assert saved["iteration"] == i
    state = c.state_dict()
    for field, value in (("motion_k", "v0"), ("seed", 0), ("stage", 9),
                         ("counts", (1, 2, 3, 4, 0)), ("scale", float("nan"))):
        with pytest.raises(ValueError):
            MotionCourse(89, 25, 50000, dict(state, **{field: value}))
    broken = deepcopy(state)
    broken["last"]["full"] = 0.
    with pytest.raises(ValueError):
        MotionCourse(89, 25, 50000, broken)
    with pytest.raises(ValueError):
        MotionCourse(89, 10, 50000)
    with pytest.raises(ValueError):
        c.imitation_scale(c.iteration)


def test_missing_iteration_cannot_be_hidden_by_the_rest_of_the_layout():
    c = MotionCourse(5, 25, 50000)
    _run(c, 1200)
    c.advance(1201, {}, {})
    resumed = MotionCourse(5, 25, 50000, c.state_dict())
    assert _run(resumed, 1500)["motion_decision"] == "invalid"
    assert resumed.stage == 0
    assert _run(resumed, 2100, _evidence(goals=70, falls=10, outside=20))["motion_decision"] == "promote"
