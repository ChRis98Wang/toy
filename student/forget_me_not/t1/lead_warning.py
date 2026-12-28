"""First hard-impact timing for K. No target or measured contact enters the actor."""
import math

import torch
from torch.nn import functional as F

from .future_risk import LEGS

VERSION = "first_hard_80_120_200_v1"
CLEAN_VERSION = "first_hard_80_120_200_clean_v2"
WEIGHT = .01
POSITIVE_WEIGHT = 8.
THRESHOLD = .05
DIAGNOSTIC_THRESHOLDS = (.01, .02)
BINS = 256


def first_hard(prob):
    """Mass of the first >60 N impact in [80,120) ms, per issued action and leg."""
    return (prob[..., 2, :, 1] - prob[..., 1, :, 1]).clamp(0., 1.)


def _weighted_log_loss(p, target):
    # Offset the training log odds by log(w) to compensate positive weighting.
    # At the population optimum p is still the original event probability.
    p = p.float().clamp(1.e-7, 1. - 1.e-7)
    w = POSITIVE_WEIGHT
    normalizer = torch.log1p((w - 1.) * p)
    return torch.where(target, w * (normalizer - p.log() - math.log(w)),
                       normalizer - torch.log1p(-p))


def timing_sum(prob, targets, valid, scale, *, clean=None):
    """Use the nested labels' terminal convention and full-rollout denominators.

    Retain a cumulative 120 ms term. In each later interval only the first
    hard crossing is positive. A continuing hit cannot create new onsets.
    The optional clean weights replace just the 80–120 ms reduction with
    the same deterministic, quiet leg-windows used in the issued report.
    """
    mask = valid[:, :, 2:, None]
    hard = targets[:, :, 1:, :, 1]
    first = hard[:, :, 1:] & ~hard[:, :, :-1]
    mass = torch.diff(prob[:, :, 1:, :, 1].float(), dim=2)
    cost = _weighted_log_loss(torch.where(mask, mass, .5), first)
    cost = torch.where(mask, cost, 0.)
    if clean is None:
        intervals = (cost.mean(-1).sum((0, 1)) * scale[2:]).sum()
    else:
        if clean.shape != first[:, :, 0].shape or not clean.is_floating_point():
            raise ValueError("Expected normalized clean weights [time, lane, leg]")
        # Do not derive a conditional probability by dividing by 1-P(contact).
        # The marginals do not specify the joint probability of an early
        # soft contact followed by a hard hit. Optimize the issued score
        # directly on the clean subset, keeping cumulative supervision intact.
        early = (cost[:, :, 0] * clean).sum()
        intervals = early + cost[:, :, 1].mean(-1).sum() * scale[3]
    complete = mask[:, :, 0]
    p120 = torch.where(complete, prob[:, :, 2, :, 1], .5)
    cumulative = _weighted_log_loss(p120, hard[:, :, 1])
    total = torch.where(complete, cumulative, 0.).mean(-1).sum()
    return (total * scale[2] + intervals) / 3.


def _eligible(peaks, valid, done):
    """One clean 80 ms lead per leg. Include terminal t+4, never its reset."""
    clean = valid & torch.isfinite(peaks).all(-1) & (peaks >= 0.).all(-1)
    alive = (clean & ~done)[:-1].unfold(0, 4, 1).all(-1)
    quiet = (peaks[:-1] <= .5).unfold(0, 4, 1).all(-1)
    complete = clean[4:] & (done[4:] | F.pad(clean[5:], (0, 0, 0, 1)))
    eligible = (alive & complete).unsqueeze(-1) & quiet
    later = F.pad(peaks[5:] > 60., (0, 0, 0, 0, 0, 1))
    positive = (peaks[4:] > 60.) | (~done[4:, :, None] & later)
    return eligible, positive


@torch.no_grad()
def clean_weights(peaks, deterministic, done, samples):
    """Normalize eligible legs once before splitting the rollout by lane.

    Inputs and outputs are training-only. The 80 ms quiet prefix is in
    the future at decision time and must never enter an actor observation.
    """
    if len(peaks) < 5:
        return torch.zeros_like(peaks, dtype=torch.float32)
    eligible, _ = _eligible(peaks, deterministic, done)
    weight = F.pad(eligible.float(), (0, 0, 0, 0, 0, 4))
    return weight.mul_(samples / weight.sum().clamp_min(1.))


def _alerts(result, prefix, n, pos, tp, fp):
    result[prefix + "tp"], result[prefix + "fp"] = tp, fp
    if pos:
        result[prefix + "recall"] = tp / pos
    if n > pos:
        result[prefix + "fpr"] = fp / (n - pos)
    if tp + fp:
        result[prefix + "precision"] = tp / (tp + fp)


@torch.no_grad()
def report(score, peaks, valid, done):
    """Score deterministic issued forecasts, once per rollout or evaluation.

    AP and the empirical 1% false-positive budget use the same whole bins.
    The budget uses the strictest cutoff attaining maximum feasible recall.
    Counts are overlapping leg-windows, not unique collision events.
    """
    result = dict(lead80_threshold=THRESHOLD)
    if len(peaks) < 5:
        return dict(result, lead80_samples=0, lead80_positives=0, lead80_negatives=0,
                    lead80_tp=0, lead80_fp=0)
    eligible, positive = _eligible(peaks, valid, done)
    p = torch.where(eligible, score[:-4].float(), 0.)
    alarm = p >= THRESHOLD
    positive = positive & eligible
    counts = torch.stack((eligible, positive, alarm & positive, alarm & ~positive)).sum((1, 2))
    error = (p - positive.float()).square().sum((0, 1))

    # Fixed shapes even when no leg alerts. No host sync inside the control loop.
    bucket = (p.sqrt() * BINS).long().clamp(0, BINS - 1).flatten()
    values = torch.stack((eligible.flatten(), positive.flatten())).float()
    hist = values.new_zeros(2, BINS).scatter_add_(1, bucket.expand_as(values), values)
    packed = torch.cat((counts.float(), error[None]), 0)
    # Count exact cutoffs on the same issued scores. The AP bins straddle
    # some of these thresholds, so cumulative bin counts are not equivalent.
    extra = [p.sum()]
    for threshold in DIAGNOSTIC_THRESHOLDS:
        alert = p >= threshold
        extra.extend(((alert & positive).sum(), (alert & ~positive).sum()))
    host = torch.cat((packed.flatten(), hist.flatten(), torch.stack(extra))).cpu()
    by_leg = host[:20].view(5, 4)
    total, hits = host[20:20 + 2 * BINS].view(2, BINS).flip(-1)
    for leg, row in zip((*LEGS, "all"), (*by_leg.unbind(1), by_leg.sum(1))):
        n, pos, tp, fp = map(int, row[:4])
        prefix = "lead80_" if leg == "all" else f"lead80_{leg.lower()}_"
        result[prefix + "samples"], result[prefix + "positives"] = n, pos
        _alerts(result, prefix, n, pos, tp, fp)
        if n:
            brier = result[prefix + "brier"] = float(row[4]) / n
            if 0 < pos < n:
                result[prefix + "bss"] = 1. - brier / ((pos / n) * (1. - pos / n))
    if result["lead80_positives"]:
        precision = hits.cumsum(0) / total.cumsum(0).clamp_min(1.)
        result["lead80_ap"] = float((precision * hits).sum()) / result["lead80_positives"]
    n, pos = result["lead80_samples"], result["lead80_positives"]
    result["lead80_negatives"] = n - pos
    if 0 < pos < n:
        # Prefix zero permits no alarms when even the top bin exceeds budget.
        # Compare integer counts so an exact 1% cutoff is always admissible.
        tp = F.pad(hits.cumsum(0, dtype=torch.int64), (1, 0))
        fp = F.pad((total - hits).cumsum(0, dtype=torch.int64), (1, 0))
        best = tp.masked_fill(fp > (n - pos) // 100, -1).argmax()
        result["lead80_recall_at_fpr01"] = int(tp[best]) / pos
        result["lead80_fpr_at_fpr01"] = int(fp[best]) / (n - pos)
    if n:
        diagnostics = host[20 + 2 * BINS:]
        result["lead80_base_rate"] = pos / n
        result["lead80_mean_pred"] = float(diagnostics[0]) / n
        for threshold, row in zip(DIAGNOSTIC_THRESHOLDS, diagnostics[1:].view(-1, 2)):
            prefix = f"lead80_p{round(100 * threshold):02d}_"
            _alerts(result, prefix, n, pos, *map(int, row))
    return result
