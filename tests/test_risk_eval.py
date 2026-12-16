import json
import math

import pytest
import torch

from qyro_t1.registry import KD, TASK
from tools.risk_eval import calibration, check_checkpoint


def test_risk_calibration_uses_all_steps_and_disjoint_bins():
    prob = torch.tensor([.1, .9, .2], dtype=torch.float64)
    gaps = torch.tensor([.020, -.003, .019])
    score = calibration(prob.logit(), gaps, torch.tensor([False, True, False]))
    assert score["steps"] == 3 and score["positives"] == 1
    assert score["rate"] == pytest.approx(1 / 3)
    assert score["mean_probability"] == pytest.approx(.4)
    assert score["mean_probability_on_hits"] == pytest.approx(.9)
    assert score["brier"] == pytest.approx(.02)
    assert score["constant_rate_brier"] == pytest.approx(2 / 9)
    assert score["bce"] == pytest.approx(-(2 * math.log(.9) + math.log(.8)) / 3)
    for bins in (score["gap_bins_m"], score["probability_bins"]):
        assert sum(b["steps"] for b in bins) == 3
        assert sum(b["positives"] for b in bins) == 1
    assert score["gap_bins_m"][0]["positives"] == 1
    assert next(b for b in score["gap_bins_m"] if b["lower"] == .020)["steps"] == 1


def test_empty_course_has_zero_risk_and_no_undefined_json_numbers():
    score = calibration(torch.tensor([-torch.inf]), None, torch.tensor([False]))
    assert score["mean_probability_on_hits"] is None
    assert score["brier"] == score["bce"] == score["rate"] == 0
    assert score["gap_bins_m"] == []
    assert score["probability_bins"][-1]["rate"] is None
    json.dumps(score, allow_nan=False)


def test_risk_eval_requires_matching_supervision_and_gait():
    ck = dict(learner={}, task=TASK, wheel_kd=KD, toy_limit_n=.5)
    with pytest.raises(ValueError, match="toy_risk"):
        check_checkpoint(ck, .5)
    ck["learner"]["toy_risk"] = {}
    check_checkpoint(ck, .5)
    with pytest.raises(ValueError, match="limit-n"):
        check_checkpoint(ck, 1.)
    with pytest.raises(ValueError, match="gait"):
        check_checkpoint(dict(ck, task=dict(TASK, speed=.3)), .5)


def test_forecast_precedes_step_and_oracle_excludes_reset_lanes(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace as NS
    from tools import risk_eval as ev

    state = torch.zeros(2, 1)
    legs = NS(state=lambda: (state.clone(),), prev=None, phase=torch.zeros(2), held=None, remaining=torch.full((2,), .04))
    legs.task = NS(wm_inputs=lambda _: (None, None), advance=lambda p: p)
    monkeypatch.setattr(ev, "limit_action", lambda task, phase, action: action)
    steps = []

    def advance(action):
        steps.append(1)
        hit = torch.tensor([True, False])  # first lane keeps colliding after its reset
        end = state + torch.tensor([[1.], [2.]])
        legs.transition = dict(s=legs.state(), next_s=(end,))
        legs.info = dict(toy_termination=hit, first_toy_substep=hit.long() * 3,
                         first_toy_body=hit.long() - 1, first_toy_force_n=hit.float(),
                         **{k: torch.zeros_like(hit) for k in ("target_blocked", "fall", "outside", "goal")})
        state[:] = end
        state[0] = -10  # auto-reset must not replace the oracle successor
        return None, None, hit, torch.zeros_like(hit), {}

    env = NS(sim=NS(wp_device=None), action_manager=NS(get_term=lambda _: legs), physics_dt=.004,
             reset=lambda: None, step=advance, close=lambda: None)
    agent = NS(wm=NS(step_full=lambda s, *_: ((s[0] + .5,),)), models={}, load_state_dict=lambda _: None,
               act=lambda *args, remaining: torch.zeros(2, 12))
    monkeypatch.setattr(ev, "env_cfg", lambda **kw: NS(scene=NS()))
    monkeypatch.setattr(ev, "ManagerBasedRlEnv", lambda *a, **kw: env)
    monkeypatch.setattr(ev, "Learner", lambda *_: agent)
    monkeypatch.setattr(ev.wp, "ScopedDevice", nullcontext)
    order = []

    def score(agent, s, end):
        order.append(len(steps))
        return end[0][:, 0], s[0][:, 0]

    monkeypatch.setattr(ev, "_score", score)
    args = NS(controller="policy", device="cpu", limit_n=.5, toys=1, steps=2, dr_profile="off")
    data, rows, _ = ev.evaluate_seed(args, dict(hidden=128, learner={}), 101)
    assert order == [0, 1, 1, 2]
    assert data.tolist() == [[.5, 0., 1., 0., 1.], [.5, 0., 2., 0., 0.], [2.5, 2., 4., 2., 0.]]
    assert rows[0]["first_time_s"] == pytest.approx(.008) and rows[0]["x_m"] == 1
    assert rows[0]["first_wm_probability"] == pytest.approx(torch.tensor(.5).sigmoid().item())
    assert rows[0]["first_wm_gap_m"] == 0 and rows[1]["first_wm_probability"] is None
    assert rows[1]["reason"] == "timeout" and rows[1]["x_m"] == 4
