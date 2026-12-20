"""Risk modes are training-only and cannot silently change on resume."""

import sys
from types import SimpleNamespace

import pytest
import torch

from qyro_t1.runner import check_toy_risk
from t1.task import STABLE_PROGRESS, TROT_CLEARANCE
from tools import strict, strict_timed


def test_strict_risk_flags_are_opt_in_and_train_only(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(strict, "train", lambda args: seen.append(args.toy_risk))
    monkeypatch.setattr(strict_timed, "train", lambda args, *_: seen.append(args.toy_risk))
    for mode in ("off", "shadow", "expected"):
        options = [] if mode == "off" else ["--toy-risk", mode]
        monkeypatch.setattr(sys, "argv", ["strict", "train", "--out", str(tmp_path), *options])
        strict.main()
        monkeypatch.setattr(sys, "argv", [
            "strict_timed", "--out", str(tmp_path / mode), "--seconds", "1", *options,
        ])
        strict_timed.main()
    assert seen == ["off", "off", "shadow", "shadow", "expected", "expected"]
    monkeypatch.setattr(sys, "argv", ["strict", "eval", "--toy-risk", "shadow"])
    monkeypatch.setattr(strict, "evaluate", lambda *_: pytest.fail("Evaluation must not start"))
    with pytest.raises(SystemExit) as exc:
        strict.main()
    assert exc.value.code == 2


def test_resume_requires_matching_risk_head_and_label_threshold():
    old = {"learner": {}, "record": {}, "toy_limit_n": .25}
    check_toy_risk("off", STABLE_PROGRESS, .5, old)
    with pytest.raises(ValueError, match="--toy-risk"):
        check_toy_risk("shadow", TROT_CLEARANCE, .5, old)
    ck = dict(old, record={"toy_risk": "shadow"})
    with pytest.raises(ValueError, match="risk head"):
        check_toy_risk("shadow", TROT_CLEARANCE, .25, ck)
    ck["learner"] = {"toy_risk": {}}
    with pytest.raises(ValueError, match="--limit-n"):
        check_toy_risk("shadow", TROT_CLEARANCE, .5, ck)
    check_toy_risk("shadow", TROT_CLEARANCE, .25, ck)
    ck["record"] = {}
    with pytest.raises(ValueError, match="risk head"):
        check_toy_risk("off", TROT_CLEARANCE, .25, ck)


@pytest.mark.parametrize("mode,reward,match", [
    ("shadow", STABLE_PROGRESS, "trot-clearance"),
    ("expected", TROT_CLEARANCE, "original --toy-risk"),
])
def test_both_trainers_reject_incompatible_experiments_before_physics(
    mode, reward, match, monkeypatch, tmp_path,
):
    args = SimpleNamespace(
        device="cpu", dr_profile="off", reward_profile=reward, limit_n=.5, toy_risk=mode,
        out=tmp_path, resume="model.pt", start_line_only=True, waypoint_mode="straight",
    )
    ck = {"record": {"toy_risk": "shadow"}, "learner": {"toy_risk": {}}, "toy_limit_n": .5}
    monkeypatch.setattr(strict, "load", lambda _: ck)
    with pytest.raises(ValueError, match=match):
        strict.train(args)
    with pytest.raises(ValueError, match=match):
        strict_timed.train(args, None, ck, 0)


def test_mjlab_load_allows_inference_but_guards_resume(tmp_path, monkeypatch):
    from qyro_t1.registry import TASK
    from qyro_t1.runner import TgiRunner
    from t1 import train

    agent = SimpleNamespace(device=torch.device("cpu"), toy_risk_mode="off", load_state_dict=lambda _: None)
    legs = SimpleNamespace(
        agent=agent, settings=TASK, kd=.5, cfg=SimpleNamespace(limit_n=.5, waypoint_mode="straight"),
        task=SimpleNamespace(reward_profile=TROT_CLEARANCE),
    )
    env = SimpleNamespace(unwrapped=SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda _: legs)))
    ck = dict(
        task=TASK, wheel_kd=.5, hidden=128, iteration=1, learner={"toy_risk": {}},
        toy_limit_n=.5, record={"toy_risk": "shadow"},
    )
    monkeypatch.setattr(train, "load", lambda _: ck)
    runner = TgiRunner(env, {}, tmp_path)
    runner.load("shadow.pt")
    assert runner.iteration == 1
    with pytest.raises(ValueError, match="original --toy-risk"):
        runner.learn(1)
