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
    assert row["lead80_positive_mean_pred"] == pytest.approx(.31)
    assert row["lead80_negative_mean_pred"] == pytest.approx(.105)
    assert row["lead80_max_pred"] == pytest.approx(.6)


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


@pytest.mark.parametrize("rate", [.001, .0038, .05, .3])
def test_motion_quiet_loss_keeps_stationary_probability(rate):
    y = torch.tensor([True, False])
    z = torch.logit(torch.tensor(rate)).requires_grad_()
    loss = warning._weighted_log_loss(z.sigmoid(), y, warning.MOTION_QUIET_WEIGHT)
    gradient, = torch.autograd.grad(rate * loss[0] + (1. - rate) * loss[1], z)
    assert gradient.item() == pytest.approx(0., abs=1.e-6)


def test_motion_boost_is_limited_to_clean_deterministic_onsets():
    _, peak, valid, done = _trace(12, 3)
    peak[4, :, 2] = 61.
    peak[1, 1, 2] = .6  # soft contact in prefix
    deterministic = valid.clone()
    deterministic[:, 2] = False  # exploration
    y, masks = future_labels(peak, valid, done, steps=STEPS)
    clean = warning.clean_weights(peak, deterministic, done, valid.numel())
    p = torch.zeros_like(y, dtype=torch.float)
    p[..., 1] = torch.tensor([.001, .002, .005, .008])[:, None]
    p.requires_grad_()
    def grad(motion):
        cost = warning.timing_sum(p, y, masks, torch.ones(4), clean=clean, motion_k=motion)
        return torch.autograd.grad(cost, p)[0]
    legacy, stronger = grad(False), grad(True)
    assert stronger[0, 0, 2, 2, 1] < legacy[0, 0, 2, 2, 1] < 0.
    torch.testing.assert_close(stronger[:, 2], legacy[:, 2])
    torch.testing.assert_close(stronger[0, 1, :, 2], legacy[0, 1, :, 2])
    torch.testing.assert_close(stronger[:, :, 3], legacy[:, :, 3])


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


def test_clean_training_and_issued_report_agree_at_contact_and_terminal_boundaries():
    score, peak, valid, done = _trace(6, 6)
    deterministic = valid.clone()
    peak[2, 0, 0] = .501  # Soft prefix on this leg only.
    peak[3, 0, 1] = .5
    peak[4, 0, :2] = 61.
    peak[5, 0, 2:] = torch.tensor([61., 60.])
    done[3, 1] = True
    done[4, 2] = True
    peak[4, 2, 0] = 61.  # Include this terminal action.
    peak[5, 2] = 100.    # Never carry reset hits across it.
    deterministic[:, 3] = False  # PPO.
    deterministic[5, 4] = False  # Missing t+5 before a nonterminal tail.
    peak[2, 5, 1] = float("nan")
    weights = warning.clean_weights(peak, deterministic, done, valid.sum())
    rows = warning.report(score, peak, deterministic, done)
    targets, masks = future_labels(peak, valid, done, steps=STEPS)
    first = targets[:, :, 2, :, 1] & ~targets[:, :, 1, :, 1]
    assert weights.shape == peak.shape and weights.dtype == torch.float32
    assert int((weights > 0).sum()) == rows["lead80_samples"] == 7
    assert int((first & (weights > 0)).sum()) == rows["lead80_positives"] == 3
    assert rows["lead80_negatives"] == 4 and not weights[1:].any()
    assert weights.sum() == pytest.approx(float(valid.sum()))
    assert not warning.clean_weights(peak[:4], valid[:4], done[:4], 24).any()
    assert not warning.clean_weights(peak, ~valid, done, 36).any()


def test_clean_onset_gradients_only_touch_quiet_deterministic_leg_windows():
    _, peak, valid, done = _trace(12, 3)
    deterministic = valid.clone()
    deterministic[:, 1] = False
    peak[1, 0, 0] = 1.
    peak[4, :, :2] = 61.
    targets, masks = future_labels(peak, valid, done, steps=STEPS)
    weights = warning.clean_weights(peak, deterministic, done, valid.sum())
    scale = valid.sum() / masks.sum((0, 1)).clamp_min(1)
    prob = torch.zeros_like(targets, dtype=torch.float)
    prob[..., 1] = torch.tensor([.01, .05, .15, .35])[:, None]
    prob.requires_grad_()
    legacy = warning.timing_sum(prob, targets, masks, scale)
    loss = warning.timing_sum(prob, targets, masks, scale, clean=weights)
    split = sum(warning.timing_sum(p, t, v, scale, clean=w) for p, t, v, w in
                zip(*(x.chunk(3, 1) for x in (prob, targets, masks, weights))))
    torch.testing.assert_close(loss, split)
    old, = torch.autograd.grad(legacy, prob)
    actual, = torch.autograd.grad(loss, prob)
    assert old[0, 0, 1, 0, 1] > 0 and actual[0, 0, 1, 0, 1] == 0
    assert actual[0, 0, 1, 1, 1] > 0 > actual[0, 0, 1, 2, 1]
    assert not actual[:, 1, 1].any()
    torch.testing.assert_close(actual[:, :, 3], old[:, :, 3])
    assert torch.isfinite(warning.timing_sum(prob, targets, masks, scale, clean=weights * 0))


def test_lower_thresholds_measure_issued_scores_without_changing_main_cutoff():
    score, peak, valid, done = _trace()
    score[0, 0] = torch.tensor([.01, .02, .049, .06])
    peak[4, 0, 0], peak[5, 0, 2] = 61., 61.
    rows = warning.report(score, peak, valid, done)
    assert rows["lead80_base_rate"] == .5
    assert rows["lead80_mean_pred"] == pytest.approx(.139 / 4.)
    assert rows["lead80_threshold"] == .05
    assert rows["lead80_tp"] == 0 and rows["lead80_fp"] == 1
    assert rows["lead80_p01_recall"] == rows["lead80_p01_fpr"] == 1.
    assert rows["lead80_p02_recall"] == .5 and rows["lead80_p02_fpr"] == 1.
    assert rows["lead80_p02_precision"] == pytest.approx(1. / 3.)
    rows = warning.report(score * 0, peak * 0, valid, done)
    assert rows["lead80_p01_fpr"] == 0.
    assert "lead80_p01_recall" not in rows and "lead80_p02_precision" not in rows
