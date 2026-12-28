"""Motion K keeps independent step sizes under one joint action KL check."""
from copy import deepcopy

import pytest
import torch

from .k_guard import guarded_step


def _optimizer():
    params = [torch.nn.Parameter(torch.zeros(())) for _ in range(4)]
    opt = torch.optim.Adam([{"params": [p]} for p in params], lr=.1)
    for p in params:
        p.grad = torch.ones_like(p)
    return opt, params


def test_actor_only_probe_keeps_odometry_and_recovers_rates_independently():
    opt, (actor, critic, odo, aux) = _optimizer()
    result = guarded_step(opt, lambda: (float(actor.square() * 40.), .008, .01), .02, motion_k=True)
    assert result["ppo_backtracks"] == 1 and result["ppo_joint_backtracks"] == 0
    assert result["ppo_kl_proposed"] == pytest.approx(.4)
    assert result["ppo_exact_kl_after"] == pytest.approx(.01)
    assert result["ppo_odo_step_scale"] == result["odo_lr_factor_next"] == 1.
    assert actor.item() == pytest.approx(-result["actor_lr_effective"])
    assert odo.item() == pytest.approx(-result["odo_lr_effective"])
    assert critic.item() == odo.item() == aux.item() == pytest.approx(-.1)
    assert all(s["step"] == 1 for s in opt.state.values())

    restored, _ = _optimizer()
    restored.load_state_dict(opt.state_dict())
    groups = restored.param_groups
    assert groups[0]["k_lr_factor"] == result["k_lr_factor_next"] < 1.
    assert groups[2]["k_lr_factor"] == 1.
    assert all("k_lr_factor" not in groups[i] for i in (1, 3))
    for group in groups:
        group["lr"] = .1 * group.get("k_lr_factor", 1.)
    recovered = guarded_step(restored, lambda: (.001, 0., 0.), .02, motion_k=True)
    assert recovered["k_lr_factor_next"] == pytest.approx(result["k_lr_factor_next"] * 1.30)
    assert recovered["odo_lr_factor_next"] == 1.


def test_odometry_motion_requires_joint_backtrack_and_final_replay():
    opt, (actor, critic, odo, aux) = _optimizer()
    trials = []

    def replay():
        trials.append((actor.item(), odo.item()))
        return float((actor + odo).square() * 10.), .003, .05

    result = guarded_step(opt, replay, .02, motion_k=True)
    assert len(trials) == 3
    assert trials[0][1] == trials[1][1]
    assert trials[1][0] == trials[2][0]
    assert trials[2][0] == trials[2][1]
    assert trials[-1] == (actor.item(), odo.item())
    assert result["ppo_backtracks"] == 2 and result["ppo_joint_backtracks"] == 1
    assert result["ppo_exact_kl_after"] == pytest.approx(.01)
    assert result["ppo_odo_step_scale"] == result["ppo_step_scale"] < 1.
    assert odo.item() == pytest.approx(-result["odo_lr_effective"])
    assert critic.item() == aux.item() == pytest.approx(-.1)
    assert all(s["step"] == 1 for s in opt.state.values())


def test_proposal_floor_does_not_relax_acceptance_bound():
    opt, (actor, _, _, _) = _optimizer()
    result = guarded_step(opt, lambda: (float(actor.square() * 1.e5), 0., 0.), .02, motion_k=True)
    assert result["actor_lr_effective"] < .1 * result["k_lr_factor_next"]
    assert result["k_lr_factor_next"] == .05
    assert float(actor.detach().square() * 1.e5) == pytest.approx(result["ppo_exact_kl_after"])
    assert result["ppo_exact_kl_after"] <= .02


@pytest.mark.parametrize("initialized", [False, True])
@pytest.mark.parametrize("last,error", [(1., RuntimeError), (float("nan"), FloatingPointError)])
def test_failed_motion_step_restores_all_parameters_moments_and_rate_factors(initialized, last, error):
    opt, params = _optimizer()
    if initialized:
        guarded_step(opt, lambda: (.018, 0., 0.), .02, motion_k=True)
    snapshot = [p.detach().clone() for p in params]
    state = deepcopy(opt.state_dict())
    values = iter([.3, .2, .1, last])
    with pytest.raises(error):
        guarded_step(opt, lambda: (next(values), 0., 0.), .02, motion_k=True)
    torch.testing.assert_close(params, snapshot, atol=0., rtol=0.)
    torch.testing.assert_close(opt.state_dict(), state, atol=0., rtol=0.)
