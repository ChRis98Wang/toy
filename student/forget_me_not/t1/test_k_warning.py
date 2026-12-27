"""Causal timing labels, rare-event calibration and deterministic forecast metrics."""
import pytest
import torch

from . import lead_warning as warning
from .future_risk import FutureRisk, forecast_report, future_labels
from .risk_windows import STEPS


def _trace(steps=6, lanes=1):
    seen = torch.ones(steps, lanes, dtype=torch.bool)
    peak = torch.zeros(*seen.shape, 4)
    return torch.zeros_like(peak), peak, seen, ~seen


def test_report_measures_issued_mass_and_per_leg_alarms():
    score, peak, valid, done = _trace()
    nested = torch.zeros(6, 1, 4, 4, 2)
    nested[0, 0, 1, :, 1] = .3
    nested[0, 0, 2, :, 1] = torch.tensor([.9, .32, .5, .31])
    score = warning.first_hard(nested)
    nested.zero_()  # An in-place actor reset must not erase the issued score.
    peak[4, 0, 0], peak[5, 0, 1], peak[4, 0, 2] = 61., 70., 60.
    row = warning.report(score, peak, valid, done)
    assert (row["lead80_samples"], row["lead80_positives"], row["lead80_tp"], row["lead80_fp"]) == (4, 2, 1, 1)
    assert row["lead80_precision"] == row["lead80_recall"] == row["lead80_fpr"] == .5
    assert row["lead80_fl_recall"] == 1. and row["lead80_fr_recall"] == 0.
    assert row["lead80_rl_fpr"] == 1. and "lead80_rl_recall" not in row
    assert row["lead80_ap"] == pytest.approx((1. + 2. / 3.) / 2.)
    brier = (.4**2 + .98**2 + .2**2 + .01**2) / 4.
    assert row["lead80_brier"] == pytest.approx(brier)
    assert row["lead80_bss"] == pytest.approx(1. - brier / .25)


def test_quiet_leg_windows_exclude_invalid_controls_and_resets():
    score, peak, valid, done = _trace(lanes=6)
    peak[1, 0, 0] = .501  # This leg only is ineligible.
    peak[2, 0, 1] = .5
    valid[3, 1] = False
    valid[5, 2] = False
    done[3, 3] = True
    peak[3, 4, 1] = float("nan")
    done[4, 5] = True
    peak[5] = 99.  # A reset must not turn lane 5 into a positive.
    row = warning.report(score, peak, valid, done)
    assert row["lead80_samples"] == 7 and row["lead80_positives"] == 3
    assert row["lead80_recall"] == 0. and "lead80_precision" not in row
    assert row["lead80_ap"] == pytest.approx(3. / 7.)


def test_tail_censoring_and_zero_base_rates():
    score, peak, valid, done = _trace(5)
    assert warning.report(score, peak, valid, done)["lead80_samples"] == 0
    done[4] = True
    row = warning.report(score, peak, valid, done)
    assert row["lead80_samples"] == 4 and row["lead80_fpr"] == 0.
    assert not any("lead80_" + k in row for k in ("recall", "bss", "ap", "precision"))
    peak[4] = 90.
    score[0] = warning.THRESHOLD
    row = warning.report(score, peak, valid, done)
    assert row["lead80_recall"] == 1. and "lead80_fpr" not in row
    assert "lead80_bss" not in row
    assert warning.report(score[:3], peak[:3], valid[:3], done[:3])["lead80_samples"] == 0


@pytest.mark.parametrize("rate", [.01, .05, .4])
def test_corrected_positive_weight_keeps_calibrated_optimum(rate):
    y = torch.tensor([True, False])
    p = torch.tensor(rate, requires_grad=True)
    cost = warning._weighted_log_loss(p, y)
    gradient, = torch.autograd.grad(rate * cost[0] + (1. - rate) * cost[1], p)
    assert gradient.item() == pytest.approx(0., abs=2.e-6)
    endpoints = torch.tensor([0., 1.])
    assert torch.isfinite(warning._weighted_log_loss(endpoints, y)).all()


def test_interval_loss_has_one_onset_per_leg_and_matches_chunking():
    _, peak, valid, done = _trace(12, 3)
    peak[3:8, 0, 0] = 100.  # Already hard by 80 ms.
    peak[4:10, 0, 1] = 61.  # One 80-120 onset, despite a long hit.
    peak[6, 0, 2] = 61.     # 120-200 onset.
    valid[3, 2] = False
    y, masks = future_labels(peak, valid, done, steps=STEPS)
    scale = valid.sum() / masks.sum((0, 1))
    prob = torch.zeros_like(y, dtype=torch.float)
    prob[..., 1] = torch.tensor([.01, .05, .15, .35])[:, None]
    prob[0, 2] = float("nan")
    prob.requires_grad_()
    loss = warning.timing_sum(prob, y, masks, scale)
    split = sum(warning.timing_sum(p, t, v, scale) for p, t, v in
                zip(prob.chunk(3, 1), y.chunk(3, 1), masks.chunk(3, 1)))
    torch.testing.assert_close(loss, split)
    loss.backward()
    assert torch.isfinite(prob.grad).all() and not prob.grad[0, 2].any()
    # Increasing P80 reduces mass in the first band. Increasing P200 adds
    # mass in the second band. The derivative signs expose repeat counting.
    assert prob.grad[0, 0, 1, 0, 1] < 0 < prob.grad[0, 0, 1, 1, 1]
    assert prob.grad[0, 0, 3, 2, 1] < 0 < prob.grad[0, 0, 3, 1, 1]


def test_real_timing_head_backprop_and_constant_baseline():
    head = FutureRisk(16)
    head.widen()
    head.enabled = False
    args = [torch.randn(12, 3, d) for d in (16, 49, 128, 12)]
    _, _, p = head(*args)
    _, peak, valid, done = _trace(12, 3)
    peak[4, :, 3] = 90.
    y, masks = future_labels(peak, valid, done, steps=STEPS)
    warning.timing_sum(p, y, masks, torch.ones(4)).backward()
    for layer in (head.windows.timing, head.predict[-1]):
        assert layer.weight.grad.norm() > 0. and torch.isfinite(layer.weight.grad).all()
    constant = torch.full((12, 3, 4, 2), 5. / 28.)
    report = forecast_report(constant, peak, valid, done, ~valid)
    assert report["all"]["hard"]["bss"] == pytest.approx(0., abs=1.e-6)
