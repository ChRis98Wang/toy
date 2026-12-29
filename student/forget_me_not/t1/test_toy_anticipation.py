"""Causal, toy-only labels. Prediction metrics must use issued scores, not Adam replay."""

from types import SimpleNamespace

import pytest
import torch

from . import toy_anticipation as ahead
from .future_risk import future_labels
from .risk_windows import STEPS


def _labels():
    peaks = torch.zeros(10, 6, 4)
    peaks[4, 0, 2] = 61.0  # eligible terminal RL, exactly 80 ms
    peaks[5, 0, 3] = 80.0  # next episode
    peaks[6, 1, 1] = 60.0  # contact only at 120 ms
    peaks[9, 1, 2] = 80.0  # exactly the last 200 ms bin
    peaks[3, 2, 3] = 5.0  # early soft contact, hard threshold not yet crossed
    peaks[5, 2, 3] = 80.0
    peaks[0, 3, 1] = 0.5  # no event
    peaks[5, 4, 2] = 90.0  # truncated role
    peaks[4, 5, 2] = 90.0  # corrupted observation
    peaks[3, 5, 3] = float("nan")
    valid = torch.ones(10, 6, dtype=torch.bool)
    valid[3, 4] = False
    done = torch.zeros_like(valid)
    done[4, 0] = True
    y, complete = future_labels(peaks, valid, done, steps=STEPS)
    return y, complete, done


def test_hazard_and_clean_warning_boundaries():
    y, complete, done = _labels()
    w = ahead.weights(y, complete, 1)
    assert w[0, 2, 0, 3, 0] == 0.0 and w[0, 2, 0, 3, 1] > 0.0
    assert w[0, 1, 0, 3, 0] == 2 * w[0, 1, 0, 0, 0]
    assert not w[0, 4:].any() and not w[-1].any()
    assert not y[0, 0, :, 3].any() and not y[0, 3].any()
    torch.testing.assert_close(w.sum((0, 1, 3)), torch.full((2, 2), 0.25))
    # Limit report to scores issued at t=0 to check every boundary.
    eligible = complete.clone()
    eligible[1:] = False
    mass = y[:, :, 2:].float() - y[:, :, 1:3].float()
    m = ahead.report(mass, y, eligible, done)
    assert m["toy_80_120_hard_positives"] == 1
    assert m["toy_80_120_rear_hard_positives"] == 1
    assert m["toy_120_200_contact_positives"] == 2
    assert m["toy_120_200_hard_positives"] == 1
    assert m["toy_120_200_rear_hard_samples"] == 5
    assert m["toy_80_120_contact_brier"] == 0.0
    assert m["toy_120_200_hard_ap"] == 1.0


def test_new_signal_trains_later_toy_predictions_and_no_gap_logits():
    y, valid, _ = _labels()
    weights = ahead.weights(y, valid, 1)
    p = torch.tensor([0.02, 0.05, 0.10, 0.16]).view(1, 1, 4, 1, 1).expand_as(y).clone().requires_grad_()
    loss = ahead.loss_sum(p, y, weights)
    loss.backward()
    assert torch.isfinite(p.grad).all()
    assert not p.grad[0, 4:].any() and not p.grad[:, :, 0].any()
    assert p.grad[0, 1, 3, 2, 1] < 0 < p.grad[0, 1, 3, 0, 1]
    assert p.grad[0, 1, 3, 1, 0] < 0 < p.grad[0, 1, 3, 1, 1]
    assert ahead.loss_sum(p.detach() - 0.001 * p.grad, y, weights) < loss.detach()
    assert ahead.loss_sum(p, y, 0.0 * weights) == 0.0


def test_worker_weighting_and_cross_lane_metrics():
    # Four fake shards, equal lane counts but only one with positives.
    n = 128
    done = torch.zeros(10, n, dtype=torch.bool)
    peaks = torch.zeros(10, n, 4)
    peaks[6, :16, 3] = 90.0
    y, valid = future_labels(peaks, ~done, done, steps=STEPS)
    mass = (y[:, :, 2:] & ~y[:, :, 1:3]).float()
    baseline = ahead.report(mass, y, valid, done)
    assert baseline["toy_120_200_hard_cross01_recall"] == 1.0
    assert baseline["toy_120_200_hard_cross01_fpr"] == 0.0
    expected = ahead.weights(y, valid, 1)
    parts = [slice(i, i + 32) for i in range(0, n, 32)]
    totals, packets = [], []
    for s in parts:
        team = SimpleNamespace(size=4, summed=lambda x: totals.append(x) or x)
        ahead.weights(y[:, s], valid[:, s], 1, team)
        team.summed = lambda x: packets.append(x) or x
        ahead.report(mass[:, s], y[:, s], valid[:, s], done[:, s], team)
    team.summed = lambda x: sum(totals)
    actual = torch.cat([ahead.weights(y[:, s], valid[:, s], 1, team) / 4 for s in parts], 1)
    torch.testing.assert_close(actual, expected)
    team.summed = lambda x: sum(packets)
    assert ahead.report(mass[:, :32], y[:, :32], valid[:, :32], done[:, :32], team) == baseline


def test_calibration_not_shifted_by_positive_weight():
    # Forecast 20% at t+80, 8% of the survivors cross in the following window.
    y = torch.zeros(1, 100, 4, 4, 2, dtype=torch.bool)
    y[:, :8, 2:] = True
    weight = torch.zeros(1, 100, 2, 4, 2)
    weight[:, :, 0] = 1.0 / 800.0

    def score(hazard):
        p = torch.tensor([0.1, 0.2, 0.2 + 0.8 * hazard, 0.99]).view(1, 1, 4, 1, 1).expand_as(y)
        return ahead.loss_sum(p, y, weight)

    assert score(0.08) < min(score(0.07), score(0.09), score(0.40))
    with pytest.raises(ValueError, match="issued"):
        ahead.report(torch.zeros(1), None, None, torch.zeros(4, 4, dtype=torch.bool))
