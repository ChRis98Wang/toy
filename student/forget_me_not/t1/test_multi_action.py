"""Numerical checks of the K-Motion multistep training-only branch."""
from copy import deepcopy

import pytest
import torch

from . import action_risk as ar, multi_action as ma
from .future_risk import future_labels
from .test_action_risk import _example


def _case():
    model, b, out = _example()
    y = torch.zeros(10, 4, 4)
    y[2, 1, 2] = 61.
    y[3, 1, 0] = 100.  # after reset
    b["measured_q"] = torch.randn_like(b["action"], requires_grad=True)
    b["sole_toy_peak_n"] = y
    b["wide_y"], b["wide_valid"] = future_labels(y, b["valid"] & ~b["takeover"],
                                                  b["done"], steps=ma.STEPS)
    student = b["valid"] & ~b["takeover"]
    fit = ma.complete_fit(b, student & b["ppo_lane"])
    b.update(ar.tracking_masks(model, b, fit, student & ~b["ppo_lane"]))
    b["action_high_gap"], b["action_fit_weights"] = ar.tail_weights(
        b["action_gap"], b["action_fit"], int(b["action_fit"].sum()))
    tr = ar.ActionRiskTrainer(model, version=ar.MULTI)
    tr.begin(781, 80, 1., 1.)
    state = (model, out["memory"], b["proprio"], b["command"], b["issued_mean"])
    return model, b, out, tr, state


def test_causal_prefix_bounds_and_error_stop():
    model, b, out, tr, state = _case()
    torch.nn.init.normal_(tr.head.effect.weight, std=.03)  # exercise a learned, nonzero tape effect
    eps = torch.zeros(10, 4, 10, 12, requires_grad=True)
    p = tr.head(*state, eps, .03)
    assert p["legs"].shape == (10, 4, 4, 4)
    assert (p["hard"] <= p["legs"]).all()
    assert p["any"].shape == (10, 4, 4)
    assert p["error"].shape == p["target"].shape == eps.shape
    assert (p["any"].diff(dim=-1) >= 0.).all() and (p["legs"].diff(dim=-2) >= 0.).all()
    assert (p["legs"].amax(-1) <= p["any"]).all()
    assert (p["any"] <= p["legs"].sum(-1).clamp_max(1.) + 1.e-6).all()
    torch.testing.assert_close(p["target"][..., 0, :], model.decode(b["issued_mean"]))
    g, = torch.autograd.grad(p["legs"][..., 2, :].sum(), eps, retain_graph=True)
    assert g[..., :6, :].abs().sum() > 0 and not g[..., 6:, :].count_nonzero()
    p["any"].sum().backward()
    assert tr.head.error.weight.grad is None
    assert tr.head.plan.weight.grad.abs().sum() > 0
    assert all(t.grad is None for t in (out["memory"], *b.values(), *model.parameters()))
    change = eps.detach().clone()
    change[..., 6, 2] += 1.
    altered = tr.head(*state, change, .03)
    for k in ("error", "target"):
        torch.testing.assert_close(altered[k][..., :6, :], p[k][..., :6, :])
    torch.testing.assert_close(altered["target"][..., 6, :] - p["target"][..., 6, :],
                               .03 * change[..., 6, :] * model.joint_scale)
    assert not torch.equal(altered["target"][..., 7, :], p["target"][..., 7, :])


def test_exploration_labels_reset_support_and_rng_isolation():
    model, b, out, tr, _ = _case()
    assert b["action_fit"].nonzero().tolist() == [[1, 1], [2, 1]]
    assert b["wide_y"][1, 1, -1, :, 1].tolist() == [False, False, True, False]
    with torch.no_grad():
        b["action"][:, [0, 2]] = torch.nan
        b["measured_q"][3:, 1] = torch.nan
    rng = torch.get_rng_state()
    loss, stats = tr.loss_sums(model, b, out, .03, .5, 0.)
    assert torch.equal(torch.get_rng_state(), rng)
    assert loss.isfinite() and stats["action_risk_rate"] == 1.
    assert stats["multi_200ms_rl_rate"] == 1. and stats["multi_40ms_fl_rate"] == 0.
    assert all(x.isfinite() for x in stats.values())
    loss.backward()
    assert all(t.grad is None for t in [*b.values(), *out.values(), *model.parameters()])
    assert tr.head.error.weight.grad.norm() > 0
    assert tr.step() > 0
    b["ppo_lane"][2, 1] = False
    assert not ma.complete_fit(b, b["valid"] & ~b["takeover"] & b["ppo_lane"]).any()


def test_frozen_guidance_only_uses_eligible_unsaturated_means():
    model, b, out, tr, state = _case()
    with torch.no_grad():
        b["issued_mean"][..., 0] = 100.
        out["mean"].copy_(b["issued_mean"])
    b["action_guide"][4, 2] = False
    tr.guide = deepcopy(tr.head).requires_grad_(False).eval()
    tr.active = True
    loss, stats = tr.loss_sums(model, b, out, .03, .5, .125)
    assert stats["action_risk_greedy_kl_before"] == 0.
    loss.backward()
    g = out["mean"].grad
    assert not g[..., 0].count_nonzero()
    assert not g[~b["action_guide"]].count_nonzero()
    assert g[b["action_guide"]].abs().sum() > 0
    assert all(t.grad is None for t in [*tr.guide.parameters(), *b.values(), out["memory"]])


@torch.no_grad()
def test_three_arm_slope_is_local_and_no_grad_safe():
    model, b, out, tr, _ = _case()
    head = tr.head.requires_grad_(False).eval()
    state = (model, out["memory"][0], b["proprio"][0], b["command"][0], b["issued_mean"][0])
    tapes, scores, ok = ma.intervention(head, *state, .03)
    assert ok.all() and not tapes["nominal"].count_nonzero()
    assert torch.equal(tapes["minus"], -tapes["plus"])
    assert torch.equal(tapes["half_plus"], .5 * tapes["plus"])
    torch.testing.assert_close(tapes["plus"].flatten(1).norm(dim=1), torch.ones(4))
    assert (scores["minus_prob"] < scores["nominal_prob"]).all()
    assert (scores["nominal_prob"] < scores["plus_prob"]).all()
    assert scores["nominal_leg_prob"].shape == (4, 4)
    for p in head.parameters():
        p.zero_()
    assert not ma.intervention(head, *state, .03)[2].any()


@pytest.mark.parametrize("std", [0., float("inf"), float("nan")])
def test_bad_intervention_scale_rejected(std):
    _, _, _, tr, state = _case()
    with pytest.raises(ValueError):
        ma.intervention(tr.head, *state, std)


def test_nominal_pretraining_never_establishes_an_action_effect():
    model, b, out, tr, _ = _case()
    tr.begin(123, 8, 1., 1., warmup=True)
    b["done"][-1] = True
    b["wide_y"], b["wide_valid"] = future_labels(torch.zeros(10, 4, 4),
        b["valid"] & ~b["takeover"], b["done"], steps=ma.STEPS)
    greedy = b["valid"] & ~b["takeover"] & ~b["ppo_lane"]
    b.update(ar.tracking_masks(model, b, ma.complete_fit(b, greedy), greedy))
    n = int(b["action_fit"].sum())
    assert n == 9
    b["action_high_gap"], b["action_fit_weights"] = ar.tail_weights(
        b["action_gap"], b["action_fit"], n)
    with torch.no_grad():
        b["action"].copy_(b["issued_mean"])
    loss, stats = tr.loss_sums(model, b, out, 1., 1/n, 0.)
    loss.backward()
    assert not tr.head.effect.weight.grad.count_nonzero()
    assert "multi_contrast_count" not in stats
    assert tr.step() > 0 and tr.updates == 0 and tr.pretrain_updates == 1
    assert all(t.grad is None for t in [*b.values(), *out.values(), *model.parameters()])
    with pytest.raises(ValueError, match="fitted"):
        ar.load_head(dict(config={"motion_k": True, "action_risk": ar.MULTI},
                          action_risk=tr.state_dict()), "cpu")


def test_multistep_report_splits_nominal_and_weights_innovations(capsys):
    from tools.k_training_check import multistep_report

    rows = [dict(toys=24, multi_pretrain=True, multi_pretrain_samples=80),
            dict(toys=24, multi_pretrain=False, multi_contrast_samples=1, multi_mirror_gain=.04),
            dict(toys=24, multi_pretrain=False, multi_contrast_samples=3, multi_mirror_gain=0.)]
    multistep_report(rows)
    text = capsys.readouterr().out
    assert "有效起点 80" in text and "预测对照 4 起点" in text and "反向 0.01 " in text
