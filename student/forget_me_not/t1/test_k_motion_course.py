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
        assert a.beta == (.8 if i <= 600 else b.beta)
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
    assert course.current(3001).beta == .8 and course.imitation_scale(3001) == 1.
    _run(course, 3300)
    assert course.current(3301).beta == .8
    _run(course, 3600, _evidence(1, 1, 0, 0))
    assert course.streak == 0
    assert _run(course, 4200)["motion_decision"] == "handoff"
    assert course.current(4201).beta == .3 and course.streak == 0
    assert _run(course, 4500)["motion_decision"] == "passed"
    assert _run(course, 4800)["motion_decision"] == "promote"
    assert course.current(4801).beta == .1
    _run(course, 6300)
    assert course.current(6301).beta == 0.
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
    for i in (1, 299, 300, 499, 500, 501, 599, 600, 601, 1034, 1499, 1500, 1501, 2217, 3000, 3015, 4199):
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


def test_warmup_exact_boundary_and_no_exploration_before_two_passes():
    c = MotionCourse(13, 25, 50000)
    limit = _evidence(goals=70, falls=10, outside=20)
    assert _run(c, 300, limit)["motion_streak"] == 1
    assert _run(c, 500, limit)["motion_next_stage"] == 0
    assert c.current(501).beta == .8
    row = _run(c, 600, limit)
    assert (row["motion_stage"], row["motion_next_stage"], row["motion_decision"]) == (0, 1, "handoff")
    assert row["motion_low_goal_rate"] == .7 and row["motion_low_fall_rate"] == .1
    assert row["motion_low_outside_rate"] == .2 and row["motion_window_layouts"] == 12
    assert row["mix_i_greedy_target"] == .2 and row["mix_i_ppo_target"] == 0.
    restored = MotionCourse(13, 25, 50000, c.state_dict())
    assert restored.last.beta == .8 and restored.current(601).beta == .3
    assert restored.last.full == restored.last.heavy == 1.
    assert restored.current(601).full == .75 and restored.current(601).heavy == .70
    row = _run(restored, 601)
    assert row["mix_i_ppo_target"] == .2 and row["mix_i_greedy_target"] == .5
    assert row["motion_warmup_end"] == 600 and row["motion_streak"] == 0


@pytest.mark.parametrize("bad,reason", [
    (_evidence(goals=69, falls=10, outside=20), "hold"),
    (_evidence(goals=70, falls=11, outside=19), "hold"),
    (_evidence(goals=70, falls=9, outside=21), "hold"),
    (_evidence(10, 9, 0, 1), "invalid"),
    (_evidence(goals=84, faults=1), "invalid"),
    ({}, "invalid"),
])
def test_failed_warmup_window_resets_streak(bad, reason):
    c = MotionCourse(55, 25, 50000)
    _run(c, 300)
    row = _run(c, 600, bad)
    assert row["motion_decision"] == reason and c.streak == 0
    assert c.current(601).phase == "warmup" and c.imitation_scale(601) == 1.
    assert _run(c, 900)["motion_decision"] == "passed"
    assert _run(c, 1200)["motion_decision"] == "handoff"


def test_warmup_uses_equal_layout_weights_and_accepts_overlapping_failure_flags():
    c = MotionCourse(19, 25, 50000)
    # A few very long, poor layouts cannot be hidden by short, numerous successes.
    dense = _evidence(1000, 1000, 0, 0)
    overlap = _evidence(11, 0, 11, 11)
    row = _run(c, 300, lambda t: overlap if t == 12 else dense)
    assert row["motion_decision"] == "hold"
    assert row["motion_low_min_episodes"] == 275
    assert row["motion_low_goal_rate"] == pytest.approx(2/3)
    with pytest.raises(ValueError, match="Invalid deterministic"):
        c.advance(301, _evidence(11, 1, 11, 11), {})


def test_pre_gate_resume_keeps_partial_data_without_fabricating_passes():
    c = MotionCourse(93, 25, 50000)
    _run(c, 500)
    state = c.state_dict()
    del state["warmup_end"]
    state["streak"] = 0  # Old first window was never scored.
    resumed = MotionCourse(93, 25, 50000, state)
    assert resumed.current(501).beta == .8 and len(resumed.pack) == 8
    assert _run(resumed, 600)["motion_streak"] == 1
    assert _run(resumed, 900)["motion_decision"] == "handoff"
    assert resumed.current(901).beta == .3
    # Old joint run. Its second window spans two policies and must not vote.
    c.warmup_end, c.streak = 500, 0
    _run(c, 545)
    state = c.state_dict()
    del state["warmup_end"]
    joint = MotionCourse(93, 25, 50000, state)
    assert joint.last.phase == "early" and joint.current(546).beta == .3
    assert _run(joint, 600)["motion_decision"] == "legacy_split"
    assert _run(joint, 900)["motion_streak"] == 1
    assert MotionCourse(93, 25, 50000, joint.state_dict()).warmup_end == 500


def test_warmup_checkpoint_rejects_impossible_exit():
    c = MotionCourse(42, 25, 50000)
    _run(c, 600)
    for end in [False, -1, 300, 499, 500, 501, 900]:
        with pytest.raises(ValueError):
            MotionCourse(42, 25, 50000, dict(c.state_dict(), warmup_end=end))


def test_new_geometry_retains_stage_but_forgets_legacy_evidence():
    c = MotionCourse(31517, 25, 50000)
    _run(c, 6437)
    before = c.current(6438), c.stage, c.warmup_end, c.scale
    c.reset_layout_evidence()
    assert c.streak == 0 and c.counts is None and len(c.pack) == 5
    assert not any(sum(row) for row in c.pack)
    restored = MotionCourse(31517, 25, 50000, c.state_dict())
    assert (restored.current(6438), restored.stage, restored.warmup_end, restored.scale) == before
    _run(restored, 6450)
    assert not any(sum(row) for row in restored.pack)
