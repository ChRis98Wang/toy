"""CPU tests for independent handoff, stress checks and checkpoint evidence."""
import json

import pytest

from .mix_adaptive_v2 import (BLOCK, LEVELS, STAGES, WARM_LAYOUTS, MixAdaptiveV2,
                              passes_final_level)


def _score(n, bad=False):
    return dict(episodes=n, goals=0 if bad else n, gentle_goals=0 if bad else n, faults=0,
                events_per_episode=6. if bad else .5, mean_peak_n=240. if bad else 20.)


def _step(s, *, fail=(), missing=None, fault=False, hit=False, count=300, readings=None, landing=(256, 2.)):
    i = s.iteration + 1
    active = s.current(i)
    student = _score(count if active.beta < 1. else 0, active.toys in fail)
    teacher = _score(100 if active.beta else 0)
    if fault:
        student["faults"] = 1
    if hit:
        student["mean_peak_n"] = 200.
    if landing is not None:
        student["landing_observed_count"] = landing[0]
        student["landing_expected_count"] = landing[2] if len(landing) > 2 else landing[0]
        student["landing_unsafe_count"] = landing[3] if len(landing) > 3 else 0
        if landing[1] is not None:
            student["landing_observed_error_cm"] = landing[1]
    domain = dict(dr_vision_ramp=1., dr_vision_heavy_share=1., dr_vision_strength_mean=1.,
                  dr_physics_full_share=1., dr_full_episodes=student["episodes"], dr_weak_episodes=0)
    if missing:
        domain.pop(missing)
    domain.update(readings or {})
    return s.advance(i, dict(student, domain=domain), teacher)


def _run_to(s, condition):
    for _ in range(400):
        if condition():
            return
        _step(s)
    pytest.fail("Missing expected handoff")


def test_cadence_and_complete_balanced_blocks_even_past_budget():
    sampler = MixAdaptiveV2(900949, 3, 6)
    seq = []
    for _ in range(WARM_LAYOUTS + BLOCK * 3):
        maps = []
        for i in range(3):
            a = sampler.current(sampler.iteration + 1)
            assert a.layout_steps == i and a.layout == len(seq)
            maps.append((a.toys, a.full, a.heavy, a.beta))
            _step(sampler)
        assert len(set(maps)) == 1
        seq.append(a.toys)
    assert seq[:2] == [80, 80]
    for start in range(WARM_LAYOUTS, len(seq), BLOCK):
        block = seq[start:start + BLOCK]
        assert set(block) == set(LEVELS)
        assert block.count(80) == 2


def test_bad_eighty_cannot_hide_or_reduce_shared_dr():
    s = MixAdaptiveV2(31517, 1, 50000)
    high = 1
    for _ in range(225):
        a = s.current(s.iteration + 1)
        row = _step(s, fail={80})
        assert row["mix_v2_dr_stage"] == high <= row["mix_v2_next_dr_stage"]
        if not row["mix_v2_full_exam"]:
            assert (a.full, a.heavy) == STAGES[high][1:3]
        high = row["mix_v2_next_dr_stage"]
        assert not s.ppo_ready
    assert high == 4 and s.stage == 1
    assert row["mix_v2_graduated"] == 8 and row["mix_v2_stage_80"] == 1
    with pytest.raises(ValueError):
        MixAdaptiveV2.require_ppo_ready(s.state_dict(), s.iteration)


@pytest.mark.parametrize("missing", ["dr_vision_ramp", "dr_vision_heavy_share", "dr_vision_strength_mean",
                                     "dr_physics_full_share", "dr_full_episodes", "dr_weak_episodes"])
def test_one_unverified_tick_blocks_full_strength_graduation(missing):
    s = MixAdaptiveV2(37, 2, 1000)
    for _ in range(240):
        row = _step(s, missing=missing if not s.iteration % 2 else None)
        if row["mix_v2_full_exam"] and not s.iteration % 2:
            assert not row["mix_v2_dr_verified"]
            assert row["mix_g_decision"] == "insufficient"
    assert all(level.stage == 3 for level in s.levels.values())


@pytest.mark.parametrize("readings", [
    {"dr_vision_ramp": .99}, {"dr_vision_strength_mean": .995}, {"dr_vision_heavy_share": .97},
    {"dr_physics_full_share": .999}, {"dr_full_episodes": 299}, {"dr_weak_episodes": 1},
])
def test_mixed_samples_never_certify_ppo_even_at_highest_migration_floor(readings):
    s = MixAdaptiveV2(24, 2, 2000, dr_floor_stage=4)
    assert (s.current(1).full, s.current(1).heavy) == (.75, .70)
    _run_to(s, lambda: s.stage == 4)
    assert not s.ppo_ready
    for _ in range(BLOCK * 4):
        row = _step(s, readings=readings)
        if row["mix_v2_full_exam"]:
            assert not row["mix_v2_dr_verified"]
        assert not row["mix_v2_ppo_ready"]
    assert row["mix_v2_verified"] == 0


def test_full_audits_and_rollbacks_are_independent():
    s = MixAdaptiveV2(40, 1, 50000)
    _run_to(s, lambda: s.stage == 4)
    assert not s.ppo_ready
    with pytest.raises(ValueError):
        MixAdaptiveV2.require_ppo_ready(s.state_dict(), s.iteration)
    _run_to(s, lambda: s.ppo_ready)
    MixAdaptiveV2.require_ppo_ready(s.state_dict(), s.iteration)
    with pytest.raises(ValueError):
        MixAdaptiveV2.require_ppo_ready(s.state_dict(), s.iteration + 1)
    failures, demotions, audit = 0, 0, []
    for _ in range(BLOCK * 4):
        a = s.current(s.iteration + 1)
        row = _step(s, hit=a.toys == 80)
        assert row["mix_v2_dr_stage"] == 4
        if a.toys == 80:
            failures += 1
            demotions += row["mix_v2_demoted"]
            audit.append(row["mix_v2_full_exam"])
            assert not s.ppo_ready
            if failures >= 3:
                assert a.beta > 0
        else:
            assert a.beta == 0 and not row["mix_v2_demoted"]
    assert demotions == 3 and s.levels[80].stage == 1
    assert all(x != y for x, y in zip(audit, audit[1:]))
    _run_to(s, lambda: s.ppo_ready)


@pytest.mark.parametrize("first, second, decision, error", [
    ((192, 2.), (64, 4.), "autonomous", 2.5),
    ((192, 6.), (64, 3.), "hold", 5.25),
    ((0, None), (256, 2.5), "autonomous", 2.5),
    ((255, 1.), (0, None), "insufficient", 1.),
    (None, (256, 1.), "insufficient", None),
    ((256, 1.), (1, None), "insufficient", None),
    ((256, 1.), (1, float("nan")), "insufficient", None),
    ((256, 1.), (1, -1.), "insufficient", None),
])
def test_final_audit_weights_actual_contacts_per_map(first, second, decision, error):
    s = MixAdaptiveV2(31, 2, 1000)
    _run_to(s, lambda: s.stage == 4)
    _step(s, landing=first)
    other = MixAdaptiveV2(31, 2, 1000, json.loads(json.dumps(s.state_dict())))
    row = _step(other, landing=second)
    assert row["mix_v2_full_exam"] and row["mix_g_stage"] == 4
    assert row["mix_g_decision"] == decision
    assert row["mix_v2_landing_error_cm"] == error
    assert row["mix_v2_landing_pass"] == (decision == "autonomous")
    assert row["mix_v2_verified"] == int(decision == "autonomous")
    assert row["mix_v2_landing_count"] == (None if error is None else first[0] + second[0])


def test_missing_dense_landings_and_corrupt_replayed_evidence_block_ppo():
    s = MixAdaptiveV2(31, 1, 1000)
    _run_to(s, lambda: s.stage == 4)
    for _ in range(4 * BLOCK):
        dense = s.current(s.iteration + 1).toys == 80
        row = _step(s, landing=None if dense else (256, 2.))
        assert not s.ppo_ready
    assert row["mix_v2_verified"] == len(LEVELS) - 1
    _run_to(s, lambda: s.ppo_ready)
    for invalid in (None, (255, 0., 255, 0), (256, 641., 256, 0), (256, -1., 256, 0), (256, float("nan"), 256, 0),
                    (256., 1., 256, 0), (256, 256., 255, 0), (256, 256., 300, 257), (256, 256.)):
        saved = s.state_dict()
        saved["history"][-1] = (*saved["history"][-1][:-1], invalid)
        with pytest.raises(ValueError, match="graduation record"):
            MixAdaptiveV2.require_ppo_ready(saved, s.iteration)


def test_restoration_at_every_tick_and_untrusted_graduation_fields():
    s = MixAdaptiveV2(23, 2, 50000, dr_floor_stage=3)
    assert (s.current(1).full, s.current(1).heavy) == (.65, .60)
    for i in range(215):
        state = json.loads(json.dumps(s.state_dict()))
        other = MixAdaptiveV2(23, 2, 50000, state)
        assert other.current(i+1) == s.current(i+1)
        fail = {80} if i < 40 else set()
        assert _step(s, fail=fail) == _step(other, fail=fail)
        assert s.state_dict() == other.state_dict()
    saved = s.state_dict()
    assert s.stage == 4 and not s.ppo_ready  # partial map
    for bad in [dict(version="adaptive_mix_v1"), dict(dr_stage=1), dict(ppo_ready=True), dict(stage=2),
                dict(last_toys=-1), dict(history=saved["history"][:-1]), dict(iteration=-1),
                dict(last=dict(saved["last"], beta=.1)), dict(interrupted=1)]:
        with pytest.raises(ValueError):
            MixAdaptiveV2(23, 2, 50000, dict(saved, **bad))
    with pytest.raises(ValueError):
        MixAdaptiveV2(23, 2, 50000, saved, dr_floor_stage=2)
    with pytest.raises(ValueError):
        MixAdaptiveV2(23, 2, 50000, saved, autonomous_only=True)


def test_restart_fault_and_insufficient_evidence_cannot_qualify():
    s = MixAdaptiveV2(5, 2, 2000)
    _run_to(s, lambda: s.ppo_ready)
    _step(s)
    restored = MixAdaptiveV2(5, 2, 2000, s.state_dict())
    restored.invalidate_partial_layout()
    row = _step(restored)
    assert row["mix_g_decision"] == "insufficient" and not restored.ppo_ready
    _run_to(restored, lambda: restored.ppo_ready)
    _step(restored, fault=True)
    assert _step(restored)["mix_g_decision"] == "fault" and not restored.ppo_ready
    _run_to(restored, lambda: restored.ppo_ready)
    _step(restored, count=0)
    assert _step(restored, count=0)["mix_g_decision"] == "insufficient" and not restored.ppo_ready


def test_ppo_never_reenables_teacher_or_requalifies_as_distillation():
    s = MixAdaptiveV2(5, 1, 500, autonomous_only=True)
    for _ in range(50):
        assert s.current(s.iteration + 1).beta == 0.
        _step(s, fail=LEVELS)
    assert not s.ppo_ready
    with pytest.raises(ValueError):
        MixAdaptiveV2.require_ppo_ready(s.state_dict(), s.iteration)
    other = MixAdaptiveV2(5, 1, 500, s.state_dict(), autonomous_only=True)
    assert other.current(51) == s.current(51)


@pytest.mark.parametrize("landing, expected_stage", [
    ((300, 20.), 1), ((300, 4.), 2), ((300, 3.), 3),
    ((300, 2., 400, 0), 1), ((300, 2., 300, 45), 3),
    ((0, None, 300, 0), 1),
])
def test_placement_limits_handoff_even_when_every_episode_succeeds(landing, expected_stage):
    s = MixAdaptiveV2(31517, 25, 10000)
    reached = {n: 0 for n in LEVELS}
    for _ in range(5000):
        row = _step(s, landing=landing)
        reached[s.last.toys] = max(reached[s.last.toys], row["mix_g_next_stage"])
    # Hard counts can regress and then recover; never pass the failing gate.
    assert set(reached.values()) == {expected_stage}
    assert s.current(5001).beta > 0.
    assert not s.ppo_ready


def test_pass_then_missing_then_pass_needs_another_pass():
    s = MixAdaptiveV2(31517, 1, 1000)
    for _ in range(WARM_LAYOUTS):
        _step(s)
    sequence = []
    for _ in range(4 * BLOCK):
        toys = s.current(s.iteration + 1).toys
        row = _step(s, landing=None if toys == 4 and len(sequence) == 1 else (256, 2.))
        if toys == 4:
            sequence.append(row["mix_g_decision"])
    assert sequence == ["pass", "insufficient", "pass", "promote"]


@pytest.mark.parametrize("landing", [(300, 20.), (0, None, 300, 0), (300, 2., 300, 45)])
def test_regular_map_revokes_pass_and_repeated_misses_restore_demonstrations(landing):
    s = MixAdaptiveV2(31517, 25, 10000)
    for _ in range(2200):
        _step(s)
    assert s.ppo_ready
    a = s.current(2201)
    assert a.toys == 24 and a.beta == 0 and a.full == .75
    for _ in range(25):
        row = _step(s, landing=landing)
    assert row["mix_g_decision"] == "hold" and not row["mix_v2_full_exam"]
    assert not s.ppo_ready and not s.levels[24].verified
    while s.current(s.iteration + 1).toys != 24:
        _step(s)
    for _ in range(25):
        row = _step(s, landing=landing)
    assert row["mix_v2_full_exam"] and row["mix_v2_demoted"]
    while s.current(s.iteration + 1).toys != 24:
        _step(s)
    a = s.current(s.iteration + 1)
    assert a.beta == .10 and a.full >= .75 and a.heavy >= .70
    assert all(level.stage == 4 for n, level in s.levels.items() if n != 24)


@pytest.mark.parametrize("partial", [False, True])
def test_pre_first_touch_ledger_retains_timeline_and_dr_but_requires_fresh_evidence(partial):
    s = MixAdaptiveV2(37, 2, 3000)
    _run_to(s, lambda: s.ppo_ready)
    if partial:
        _step(s)
    saved = s.state_dict()
    saved.pop("landing_protocol")
    saved.pop("history_origin")
    saved["history"] = [(*entry[:-1], entry[-1][:2]) for entry in saved["history"]]
    saved["landing"] = saved["landing"][:2]
    restored = MixAdaptiveV2(37, 2, 3000, saved)
    assert not restored.ppo_ready and restored.iteration == s.iteration
    assert restored.current(s.iteration + 1).toys == s.current(s.iteration + 1).toys
    assert restored.dr_stage == 4 and restored.stage == 1
    with pytest.raises(ValueError, match="graduated"):
        MixAdaptiveV2.require_ppo_ready(saved, saved["iteration"])
    again = MixAdaptiveV2(37, 2, 3000, json.loads(json.dumps(restored.state_dict())))
    assert restored.state_dict() == again.state_dict()
    if partial:
        assert _step(again)["mix_g_decision"] == "insufficient"
    _run_to(again, lambda: again.ppo_ready)
    MixAdaptiveV2.require_ppo_ready(again.state_dict(), again.iteration)


def test_frozen_evaluation_requires_all_final_level_evidence():
    student = dict(_score(256), landing_observed_count=270, landing_expected_count=300,
                   landing_observed_error_cm=2.5, landing_unsafe_count=27)
    teacher = _score(64)
    assert passes_final_level(student, teacher)
    for update in ({"landing_observed_error_cm": 2.501}, {"landing_expected_count": 301},
                   {"landing_unsafe_count": 28}, {"landing_observed_count": 0},
                   {"faults": 1}, {"gentle_goals": 200}, {"events_per_episode": 4.},
                   {"mean_peak_n": 81.}, {"mean_peak_n": float("nan")}, {"goals": True}):
        assert not passes_final_level(dict(student, **update), teacher)
    for key in student:
        reduced = student.copy()
        del reduced[key]
        assert not passes_final_level(reduced, teacher)
    assert not passes_final_level(student, _score(63))
    assert not passes_final_level(student, dict(teacher, faults=1))
