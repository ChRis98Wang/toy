"""Regression checks for shared limb risk and deterministic onset ranking."""
import torch

from .future_risk import future_labels
from .k_motion_forecast import LegForecast, rank_sum, rank_weights
from .lead_warning import clean_weights
from .risk_windows import STEPS, RiskWindows


def test_per_leg_decoder_preserves_order_and_nested_probabilities():
    torch.manual_seed(9)
    net = LegForecast()
    sensors = torch.randn(2, 3, 49)
    x = torch.randn(2, 3, 96)
    field = torch.randn(2, 3, 12, requires_grad=True)
    slots = torch.randn(2, 3, 128, requires_grad=True)
    original = net(x, sensors, slots, field)
    assert all((p == 0.).all() for p in original)
    with torch.no_grad():
        net.out[-1].weight.normal_(0., .04)
    logits, split = net(x, sensors, slots, field)
    other = sensors.clone()
    other[..., 12:15] += 2.  # RL position changes, other legs held fixed
    second = net(x, other, slots, field)[0]
    assert not torch.equal(logits[..., 2, :], second[..., 2, :])
    torch.testing.assert_close(logits[..., [0, 1, 3], :], second[..., [0, 1, 3], :])
    from .future_risk import probabilities
    p, cmd = RiskWindows(96)(x, x, probabilities(logits), react=False, timing_delta=split)
    assert cmd is None and (p[..., 1] <= p[..., 0]).all()
    assert (p.diff(dim=2) >= 0).all() and p.min() >= 0 and p.max() <= 1
    p.sum().backward()
    assert net.local.weight.grad.abs().sum() > 0 and field.grad is None and slots.grad is None


def test_rank_positive_moves_above_hardest_false_alarm_without_supervising_other_legs():
    peaks = torch.zeros(18, 3, 4)
    peaks[7, :, 2] = 81.
    deterministic = torch.ones(18, 3, dtype=torch.bool)
    deterministic[:, 1] = False
    done = torch.zeros_like(deterministic)
    done[6, 2] = True
    y, _ = future_labels(peaks, deterministic, done, steps=STEPS)
    clean = clean_weights(peaks, deterministic, done, 54)
    weight = rank_weights(y, clean, 54)
    assert torch.nonzero(weight).tolist() == [[2, 0, 2], [3, 0, 2]]
    prob = torch.full(y.shape, .01)
    prob[:, :, 2] += .01
    prob[9, 0, 2, 2, 1] = .09
    prob[7, 0, 2, 2, 1] = .99  # already touching, excluded
    prob.requires_grad_()
    loss = rank_sum(prob, y, clean, weight)
    parts = sum(rank_sum(*(v[:, i:i+1] for v in (prob, y, clean, weight))) for i in range(3))
    torch.testing.assert_close(parts, loss)
    loss.backward()
    grad = prob.grad[:, :, 2, :, 1]
    assert grad[9, 0, 2] > 0 and grad[2, 0, 2] < 0 and grad[3, 0, 2] < 0
    assert grad.count_nonzero() == 3


def test_ranking_with_missing_class_or_no_valid_windows():
    y = torch.zeros(3, 2, 4, 4, 2, dtype=torch.bool)
    y[:, 0, 2, :, 1] = True
    clean = torch.ones(3, 2, 4)
    clean[:, 1, 2] = 0
    w = rank_weights(y, clean, 6)
    assert not w.any()
    p = torch.zeros_like(y, dtype=torch.float32, requires_grad=True)
    loss = rank_sum(p, y, clean, w)
    loss.backward()
    assert loss.item() == 0. and not p.grad.any()
