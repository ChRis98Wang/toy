"""Focused scheduling, independent of Lab, model weights and wall-clock speed."""
import json

import pytest

from .mix_adaptive_v2 import LEVELS, MixAdaptiveV2, STAGES
from .mix_h import DEMONSTRATION, FADE_END, IMITATION_END, MIN_MAPS, PERCEPTION, MixH
from .test_mix_adaptive_v2 import _run_to, _step


def _next(s):
    return s.current(s.iteration + 1)


def _practice(s):
    for _ in range(IMITATION_END * s.layout_iters):
        assert _next(s).toys == 4
        row = _step(s)
        assert not row["mix_h_count_changed"]
    assert s.stage == 1 and s.maps_at_focus == 0 and not s.review


def test_stalled_student_keeps_practicing_but_teacher_fades_and_dr_never_weakens():
    s = MixH(31517, 25, 10000)
    beta = []
    for layout in range(FADE_END + 20):
        active = _next(s)
        beta.append(active.beta)
        assert active.toys == 4 and active.layout == layout
        assert (active.full, active.heavy) == (.25, .30)
        for tick in range(s.layout_iters):
            a = _next(s)
            assert (a.layout, a.layout_steps, a.toys, a.beta) == (layout, tick, 4, active.beta)
            row = _step(s, fail=LEVELS)
            assert row["mix_g_assist"] == 0. and row["mix_g_base_beta"] == active.beta
            assert not row["mix_h_count_changed"] and not row["mix_v2_ppo_ready"]
            assert row["mix_h_next_beta"] == _next(s).beta
            assert row["mix_h_phase"] == ("perception" if layout < PERCEPTION else
                                          "imitation" if layout < IMITATION_END else "handoff")
    assert beta == sorted(beta, reverse=True)
    assert 25 * PERCEPTION == 300 and 25 * DEMONSTRATION == 400
    assert beta[:DEMONSTRATION] == [1.] * DEMONSTRATION and beta[DEMONSTRATION] < 1.
    assert beta[IMITATION_END-1] == pytest.approx(.30)
    assert beta[FADE_END-1:] == pytest.approx([.10] * (len(beta) - FADE_END + 1))
    assert s.stage == 1
    assert {"arrival", "gentle", "event_ratio", "peak_gap"} <= set(row["mix_h_gate_failures"])


@pytest.mark.parametrize("miss", [{"fail": {4}}, {"landing": None}, {"fault": True}, {"count": 0}])
def test_needs_recent_consecutive_passes_before_unlocking_a_harder_count(miss):
    s = MixH(37, 1, 5000)
    _practice(s)
    # An early two-pass promotion does not excuse a later miss.
    assert _step(s)["mix_g_decision"] == "pass"
    assert _step(s)["mix_g_decision"] == "promote"
    assert not _step(s, **miss)["mix_h_count_changed"]
    assert not _step(s)["mix_h_count_changed"]
    assert _next(s).toys == 4
    assert _step(s)["mix_h_count_changed"]
    assert _next(s).toys == 8
    assert not _step(s, fail={8})["mix_h_count_changed"]
    assert not _step(s, fail={8})["mix_h_count_changed"]
    assert not _step(s, fail={8})["mix_h_count_changed"]
    assert not _step(s)["mix_h_count_changed"]
    assert _step(s)["mix_h_count_changed"] and _next(s).toys == 12


def test_each_count_has_a_minimum_residence_and_review_covers_all_counts_on_failures():
    s = MixH(77, 2, 10000)
    _practice(s)
    assert MIN_MAPS >= 4
    for review in (False, True):
        for toys in LEVELS:
            for slot in range(MIN_MAPS):
                for tick in range(s.layout_iters):
                    a = _next(s)
                    assert a.toys == toys and a.layout_steps == tick
                    row = _step(s, fail=LEVELS if review else ())
                    assert row["mix_h_practice_maps"] == slot + 1
                    assert row["mix_h_review"] is review
                    assert row["mix_h_count_changed"] == (slot + 1 == MIN_MAPS and tick == 1)
                    assert not s.ppo_ready
            assert s.review == (review or toys == LEVELS[-1])
    assert _next(s).toys == 4


def test_h_dr_floor_independent_of_demotion_and_every_count_needs_a_full_audit():
    s = MixH(37, 1, 5000, dr_floor_stage=3)
    _practice(s)
    high = 3
    for _ in range(160):
        a = _next(s)
        # No unverified exposure can certify the final density.
        row = _step(s, missing="dr_vision_strength_mean" if a.toys == 80 else None)
        assert row["mix_v2_dr_stage"] == high <= row["mix_v2_next_dr_stage"]
        if row["mix_v2_full_exam"]:
            assert a.full == a.heavy == 1.
            if a.toys == 80:
                assert row["mix_g_decision"] == "insufficient"
        else:
            assert (a.full, a.heavy) == STAGES[high][1:3]
        high = row["mix_v2_next_dr_stage"]
        assert not s.ppo_ready
    assert high == 4 and s.levels[80].stage == 3 and not s.levels[80].verified
    with pytest.raises(ValueError):
        MixH.require_ppo_ready(s.state_dict(), s.iteration)
    _run_to(s, lambda: s.stage == 4)
    assert not s.ppo_ready
    _run_to(s, lambda: s.ppo_ready)
    MixH.require_ppo_ready(s.state_dict(), s.iteration)
    for _ in range(2 * MIN_MAPS):
        assert _next(s).full >= .75 and _next(s).heavy >= .70
        row = _step(s, fail=LEVELS)
        assert not s.ppo_ready
    assert any(level.stage < 4 for level in s.levels.values())


def test_partial_restart_does_not_count_as_a_pass():
    s = MixH(41, 2, 5000)
    _practice(s)
    for _ in range(2 * MIN_MAPS - 1):
        _step(s)
    restored = MixH(41, 2, 5000, s.state_dict())
    restored.invalidate_partial_layout()
    row = _step(restored)
    assert row["mix_g_decision"] == "insufficient" and not row["mix_h_count_changed"]
    for _ in range(3):
        assert not _step(restored)["mix_h_count_changed"]
    assert _step(restored)["mix_h_count_changed"]


def test_history_reconstructs_focus_and_pending_streak_and_rejects_cross_protocol_restore():
    s = MixH(31517, 2, 10000)
    legacy = MixAdaptiveV2(31517, 2, 10000)
    for i in range(320):
        state = json.loads(json.dumps(s.state_dict()))
        other = MixH(31517, 2, 10000, state)
        assert (s.focus, s.maps_at_focus, s.clean_maps, s.review) == (
            other.focus, other.maps_at_focus, other.clean_maps, other.review)
        assert _next(other) == _next(s)
        failure = {4, 8} if 68 <= i < 84 else set()
        assert _step(s, fail=failure) == _step(other, fail=failure)
        assert other.state_dict() == s.state_dict()
    assert s.review and s.ppo_ready
    with pytest.raises(ValueError):
        MixH(31517, 2, 10000, legacy.state_dict())
    with pytest.raises(ValueError):
        MixAdaptiveV2(31517, 2, 10000, s.state_dict())
    for changes in (dict(history_origin=(0, 4)), dict(last_toys=0), dict(stage=2), dict(ppo_ready=False)):
        with pytest.raises(ValueError):
            MixH(31517, 2, 10000, {**s.state_dict(), **changes})


def test_ppo_has_no_warmup_or_teacher_even_on_failure():
    s = MixH(69, 1, 500, autonomous_only=True)
    for toys in LEVELS:
        for _ in range(MIN_MAPS):
            a = _next(s)
            assert a.toys == toys and a.beta == 0.
            assert a.full >= .75 and a.heavy >= .70
            row = _step(s, fail=LEVELS)
            assert row["mix_h_phase"] == "ppo" and not s.ppo_ready
    restored = MixH(69, 1, 500, s.state_dict(), autonomous_only=True)
    assert _next(restored) == _next(s)
    with pytest.raises(ValueError):
        MixH.require_ppo_ready(s.state_dict(), s.iteration)
