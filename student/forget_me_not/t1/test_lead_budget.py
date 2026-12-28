"""Empirical low-false-alarm performance on deterministic quiet leg-windows."""
import pytest
import torch

from .lead_warning import report


def _batch():
    # One eligible terminal prediction per leg, 4 positive and 100 negative.
    peaks = torch.zeros(5, 26, 4)
    peaks[4, 0] = 61.
    valid = torch.ones(5, 26, dtype=torch.bool)
    done = torch.zeros_like(valid)
    done[4] = True
    return torch.zeros_like(peaks), peaks, valid, done


def test_recall_at_exact_budget_rejects_whole_tied_bin():
    score, peaks, valid, done = _batch()
    score[0, 0] = torch.tensor([.95, .7, .6, .5])
    score[0, 1, :2] = torch.tensor([.8, .5])
    row = report(score, peaks, valid, done)
    assert row["lead80_recall_at_fpr01"] == .75
    assert row["lead80_fpr_at_fpr01"] == .01
    assert row["lead80_recall"] == 1. and row["lead80_fpr"] == .02


def test_first_bin_over_budget_permits_silence_even_for_close_scores():
    score, peaks, valid, done = _batch()
    score[0, 0] = .9999
    score[0, 1, :2] = .999
    row = report(score, peaks, valid, done)
    assert row["lead80_recall_at_fpr01"] == row["lead80_fpr_at_fpr01"] == 0.


def test_excludes_other_lanes_and_keeps_strictest_equal_recall_cutoff():
    score, peaks, valid, done = _batch()
    valid[:, -1] = False
    score[0, -1] = 1.
    score[0, 0, :2] = .9
    score[0, 1, 0] = .8
    score[0, 0, 2:] = .7
    row = report(score, peaks, valid, done)
    assert row["lead80_negatives"] == 96
    assert row["lead80_recall_at_fpr01"] == .5
    assert row["lead80_fpr_at_fpr01"] == 0.
    valid[:, -1] = True
    score[0, -1] = 0.
    score[0, 0] = .9
    row = report(score, peaks, valid, done)
    assert row["lead80_recall_at_fpr01"] == 1.
    assert row["lead80_fpr_at_fpr01"] == 0.


@pytest.mark.parametrize("peak", [0., 61., None])
def test_undefined_budget_is_omitted(peak):
    score, peaks, valid, done = _batch()
    if peak is None:
        valid.zero_()
    else:
        peaks[4] = peak
    row = report(score, peaks, valid, done)
    assert "lead80_recall_at_fpr01" not in row and "lead80_fpr_at_fpr01" not in row


def test_cross_lane_budget_uses_other_folds_negatives_and_reports_actual_false_alarms():
    # Each fold contains 4 positives and 100 negatives. The two highest
    # false alarms are tied. The high-scoring fold is a distribution shift.
    peaks = torch.zeros(5, 52, 4)
    peaks[4, :2] = 61.
    valid = torch.ones(5, 52, dtype=torch.bool)
    done = torch.zeros_like(valid)
    done[-1] = True
    score = torch.zeros_like(peaks)
    score[0, :2] = .04
    score[0, 2, :2] = .03
    score[0, 3, :2] = .06
    row = report(score, peaks, valid, done)
    assert row["lead80_tp"] == 0 and row["lead80_fp"] == 2  # untouched 5% cutoff
    assert row["lead80_cross01_positives"] == 8
    assert row["lead80_cross01_tp"] == 4 and row["lead80_cross01_recall"] == .5
    assert row["lead80_cross01_fp"] == 2 and row["lead80_cross01_fpr"] == .01
    # No retuning when measured false alarms exceed the calibration budget.
    score[0, 3] = .06
    assert report(score, peaks, valid, done)["lead80_cross01_fpr"] == .02
    valid[:, 2] = False
    assert "lead80_cross01_tp" not in report(score, peaks, valid, done)
