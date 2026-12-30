"""Regression tests for finite policy rejections at periodic history checks."""
from copy import deepcopy
import json

import pytest
import torch

from . import distill, k_motion_replay
from .k_guard import guarded_step
from .k_motion_course import MotionCourse
from .kl_recovery import KLRejected, history_probe, record_rejection
from .test_k_motion_guard import _optimizer
from .test_k_stable_config import _record_issued_means
from .test_mix_i import _joint_fixture


@pytest.mark.parametrize("peak", [.0217455, .0441553, .0243589])
def test_audit_plateau_rolls_back_adam_and_all_groups(peak):
    opt, params = _optimizer()
    opt.param_groups[-1]["k_role"] = "risk"
    opt.step()
    old = deepcopy(opt.state_dict())
    weights = [p.detach().clone() for p in params]
    history = iter([0.] + [peak]*7)
    with pytest.raises(KLRejected, match="6 retries") as rejected:
        guarded_step(opt, lambda: (.001, .001, .01), .02, motion_k=True, retries=6,
                     audit=lambda: next(history))
    assert rejected.value.details["ppo_rejected_rebuilt_kl"] == peak
    assert rejected.value.reason == "post_update"
    torch.testing.assert_close(params, weights, rtol=0, atol=0)
    assert opt.state_dict()["param_groups"] == old["param_groups"]
    torch.testing.assert_close(opt.state_dict()["state"], old["state"], rtol=0, atol=0)


def test_last_probe_crosses_a_discrete_boundary_without_relaxing_kl():
    opt, (actor, _, _, _) = _optimizer()
    opt.param_groups[-1]["k_role"] = "risk"
    result = guarded_step(opt, lambda: (.0441553 if abs(actor.item()) > .002 else .007, 0., 0.),
                          .02, retries=6, motion_k=True)
    assert result["ppo_backtracks"] == 6
    assert result["ppo_exact_kl_after"] == .007
    assert 0. < abs(actor.item()) <= .002


@pytest.mark.parametrize("narrow,wide,failure", [
    (.003, .000001, None), (.003, .001, KLRejected),
    (float("nan"), 0., FloatingPointError), (float("inf"), 0., FloatingPointError),
])
def test_preflight_escalates_once_and_does_not_mask_bad_replay(monkeypatch, narrow, wide, failure):
    calls, diagnostics = [], {}
    def prepare(model, initial, data, std, *, full_width):
        def probe():
            calls.append(full_width)
            return wide if full_width else narrow
        return probe

    monkeypatch.setattr(k_motion_replay, "prepare_audit", prepare)
    probe = history_probe(None, None, {}, .1, None, None, .02, diagnostics)
    opt, _ = _optimizer()
    if failure:
        with pytest.raises(failure):
            guarded_step(opt, lambda: (.0001, 0., 0.), .02, motion_k=True, audit=probe)
        assert not opt.state
        assert calls == ([False] if failure is FloatingPointError else [False, True])
    else:
        row = guarded_step(opt, lambda: (.0001, 0., 0.), .02, motion_k=True, audit=probe)
        assert calls == [False, True, True]
        assert diagnostics["ppo_history_full_width"]
        assert row["ppo_rebuilt_kl_before"] == row["ppo_rebuilt_kl_after"] == wide


def test_repeated_rejections_stop_and_success_resets_streak():
    row = dict(ppo_update_rejected=True, ppo_reject_reason="post_update", student_updates=0,
               ppo_rejected_kl=.0441553)
    assert record_rejection(row, 0, 2016) == 1
    assert record_rejection(row, 1, 2017) == 2
    assert record_rejection({"student_updates": 1}, 2, 2018) == 0
    with pytest.raises(RuntimeError, match="consecutive 3/3"):
        record_rejection(row, 2, 2018)


def test_failure_drops_only_one_rollout_and_forces_next_audit(monkeypatch, tmp_path):
    from tools.k_training_check import report
    teacher = _joint_fixture(monkeypatch, tmp_path)
    _record_issued_means(monkeypatch)
    out = tmp_path / "run"
    out.mkdir()
    base = ["--toy-root", str(tmp_path), "--device", "cpu", "--no-tensorboard",
            "--profile", "small", "--num-envs", "3", "--batch-envs", "2"]
    distill.train(distill.options([*base, "--teacher", str(teacher), "--fresh-k", "full", "--motion-k",
                                   "--out", str(out), "--until", "602", "--stop-after", "1"]), tmp_path)
    latest = out / "latest.pt"
    ck = torch.load(latest, weights_only=True)
    cfg = ck["config"]
    course = MotionCourse(cfg["seed"], 25, 602)
    stable = dict(episodes=20, goals=18, falls=1, outside=1, faults=0)
    for i in range(1, 601):
        course.advance(i, {"domain": {"mix_i_greedy_" + k: v for k, v in stable.items()}}, {})
    ck.update(iteration=600, mix_g=course.state_dict(), steps_collected=600*cfg["num_envs"]*cfg["steps"])
    torch.save(ck, latest)
    actual = k_motion_replay.prepare_audit
    values = iter([0.] + [.0441553]*7)
    def prepare(*args, **kwargs):
        monkeypatch.setattr(k_motion_replay, "prepare_audit", actual)
        return lambda: next(values)

    monkeypatch.setattr(k_motion_replay, "prepare_audit", prepare)
    distill.train(distill.options([*base, "--preset", distill.SYNC_PRESET, "--fast-distill",
                                   "--resume", str(latest)]), tmp_path)
    bad, good = [json.loads(row) for row in (out / "metrics.jsonl").read_text().splitlines()][-2:]
    assert bad["student_updates"] == bad["ppo_epochs"] == bad["actor_lr_effective"] == 0
    assert bad["ppo_kl_stop"] and bad["ppo_update_rejected"] and bad["ppo_reject_streak"] == 1
    assert bad["ppo_rejected_rebuilt_kl"] == .0441553 and "ppo_exact_kl_after" not in bad
    assert good["ppo_history_audited"] and good["student_updates"] == 1
    assert not good["ppo_update_rejected"] and good["ppo_guard_kl_after"] <= .02
    restored = torch.load(latest, weights_only=True)
    assert max(s["step"] for s in restored["optimizer"]["state"].values()) == 2
    report([bad, good], None)
