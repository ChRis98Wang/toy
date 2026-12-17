"""Only full, start-line episodes can change strict toy density."""

from dataclasses import asdict

import torch

from tools.strict_course import StrictCourse


def rollout(course, x, done, goals, hits=None):
    done = torch.as_tensor(done, dtype=torch.bool)
    position = torch.zeros(*done.shape, 3)
    position[..., 0] = torch.as_tensor(x)
    info = dict(goal=torch.as_tensor(goals, dtype=torch.bool),
                toy_termination=torch.zeros_like(done) if hits is None else torch.tensor(hits).bool())
    return course.observe(dict(s=(position,), done=done), info)


def layout(course, successes):
    done = torch.ones(1, course.window, dtype=torch.bool)
    return rollout(course, 0, done, torch.arange(course.window)[None] < successes)


def test_strict_thresholds_streaks_and_resume():
    course = StrictCourse(window=20)
    assert course.stage() == ("strict-16", 16, 2000)
    for n in (13, 12, 13):
        assert layout(course, n)["strict_decision"] == "hold"
    course = StrictCourse(**asdict(course))
    result = layout(course, 13)
    assert result["strict_success_rate"] == 0.65
    assert result["strict_decision"] == "promote"
    assert result["strict_next_toys"] == 32
    assert course.stage() == ("strict-32", 32, 2004)
    for n in (4, 5, 4):
        assert layout(course, n)["strict_decision"] == "hold"
    assert layout(course, 4)["strict_decision"] == "demote"
    assert course.stage() == ("strict-16", 16, 2008)


def test_strict_waits_for_admitted_starts_instead_of_fastest_finishes():
    course = StrictCourse(window=2)
    # The third world spawns inside the field, then returns to x=0 without a reset.
    result = rollout(course, [[0, 0, .6]], [[0, 0, 0]], [[0, 0, 0]])
    assert result["strict_pending"] == 2 and result["strict_success_rate"] is None
    result = rollout(course, [[.5, .4, 0], [1, 0, 0]], [[0, 1, 1], [0, 1, 1]],
                     [[0, 1, 1], [0, 0, 0]], [[0, 1, 0], [0, 0, 0]])
    # The simultaneous goal and toy strike fails. Later short episodes cannot replace world 0.
    assert result["strict_episodes"] == 1 and result["strict_successes"] == 0
    assert result["strict_decision"] == "collect" and course.stage()[2] == 2000
    result = rollout(course, [[3, 0, 0]], [[1, 1, 1]], [[1, 0, 0]])
    assert result["strict_episodes"] == 2 and result["strict_success_rate"] == .5
    assert course.stage()[2] == 2001


def test_strict_resets_across_rollouts_and_refills_interrupted_worlds():
    course = StrictCourse(window=3)
    rollout(course, [[.6], [0]], [[0], [1]], [[0], [1]])  # Interior start, excluded.
    result = rollout(course, [[0], [.7], [0], [0]], [[1], [1], [1], [0]], [[0], [1], [1], [0]])
    assert result["strict_episodes"] == 2 and result["strict_pending"] == 1
    assert result["strict_successes"] == 1  # A timeout counts, an interior goal does not.
    course = StrictCourse(**asdict(course))
    result = rollout(course, [[0, 0]], [[1, 1]], [[1, 0]])
    assert result["strict_episodes"] == result["strict_window"] == 3
    assert result["strict_success_rate"] == 2 / 3


def test_strict_floor_and_final_rotation():
    course = StrictCourse(window=1)
    for toys in (8, 4, 4):
        layout(course, 0)
        layout(course, 0)
        assert course.stage()[1] == toys
    for toys in (8, 16, 32, 64, 96, 112):
        layout(course, 1)
        layout(course, 1)
        assert course.stage()[1] == toys
    layout(course, 1)
    layout(course, 1)
    assert sorted(layout(course, 1)["strict_next_toys"] for _ in range(4)) == [96, 112, 112, 128]


def test_strict_params_follow_level_and_saved_window():
    import pytest

    assert StrictCourse.restore(None, None, 4).window == 128
    assert StrictCourse.restore(None, None, 512).window == 1024
    course = StrictCourse.restore(None, 1, 64)
    for expected in [3e-5] * 4 + [1e-5] * 2:
        assert course.actor_lr() == expected
        layout(course, 1)
        layout(course, 1)
    ck = {"strict_course": asdict(course)}
    assert StrictCourse.restore(ck, None, 8).window == 1
    with pytest.raises(ValueError, match="success-episodes"):
        StrictCourse.restore(ck, 8, 8)
    with pytest.raises(ValueError):
        StrictCourse.restore({}, None, 8)
    with pytest.raises(ValueError):
        StrictCourse(window=0)


def test_progressive_uses_intermediate_levels_and_same_strict_gates():
    course = StrictCourse.restore(None, 20, 4, mode="progressive")
    assert course.stage() == ("strict-16", 16, 2000)
    for toys in (12, 8, 6, 4, 2, 2):
        assert layout(course, 4)["strict_decision"] == "hold"
        before = course.stage()[1]
        result = layout(course, 4)
        assert result["strict_course"] == "progressive"
        assert result["strict_next_toys"] == toys
        assert result["strict_decision"] == ("hold" if toys == before else "demote")
    for toys in (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 112):
        assert layout(course, 13)["strict_decision"] == "hold"
        assert layout(course, 13)["strict_decision"] == "promote"
        assert course.stage()[1] == toys
        assert course.actor_lr() == (1e-5 if toys == 112 else 3e-5)
    layout(course, 13)
    assert layout(course, 13)["strict_decision"] == "promote"
    assert sorted(layout(course, 5)["strict_next_toys"] for _ in range(4)) == [96, 112, 112, 128]


def test_saved_modes_cannot_be_silently_reindexed():
    import pytest

    course = StrictCourse(window=20, mode="progressive")
    layout(course, 13)
    ck = {"strict_course": asdict(course)}
    restored = StrictCourse.restore(ck, None, 512)
    assert restored.mode == "progressive" and restored.window == 20
    assert layout(restored, 13)["strict_next_toys"] == 24
    with pytest.raises(ValueError, match="strict-course"):
        StrictCourse.restore(ck, None, 512, mode="classic")
    old = {"strict_course": {"window": 20, "level": 2, "streak": 1}}
    assert layout(StrictCourse.restore(old, None, 4), 13)["strict_next_toys"] == 32
    with pytest.raises(ValueError, match="strict-course"):
        StrictCourse.restore(old, None, 4, mode="progressive")
