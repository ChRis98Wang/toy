"""Mix F. Forecast observed toy impacts on student-controlled trajectories."""
import torch
from torch import nn
from torch.nn import functional as F

from .foot_memory import READ_SIZE, TTL

VERSION = "limb_peak_6x20ms_v1"
HORIZON = 6
WEIGHT = .01
LEGS = ("FL", "FR", "RL", "RR")
MAX_CORRECTION_RAD = .05


@torch.no_grad()
def future_labels(peaks, valid, done, *, horizon=HORIZON):
    """Return [T,N,4,2] events and [T,N] validity for the requested transitions.

    peaks[t] is measured AFTER action t. Include a terminal transition, never
    the reset that follows it. Discard truncated tails and invalid trajectories
    regardless of whether they already contain a positive event.
    """
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Expected a positive integer forecast horizon")
    if (peaks.shape != (*valid.shape, 4) or valid.ndim != 2 or valid.dtype != torch.bool
            or done.shape != valid.shape or done.dtype != torch.bool):
        raise ValueError("Expected per-leg peaks[T,N,4] and boolean valid/done[T,N]")
    clean = valid & torch.isfinite(peaks).all(-1) & (peaks >= 0).all(-1)
    base = torch.where(clean[..., None], peaks, 0.)
    maximum, complete = base, clean
    for _ in range(horizon - 1):
        following = F.pad(maximum[1:], (0, 0, 0, 0, 0, 1))
        maximum = torch.maximum(base, torch.where(done[..., None], 0., following))
        complete = clean & (done | F.pad(complete[1:], (0, 0, 0, 1)))
    return torch.stack((maximum > .5, maximum > 60.), -1), complete


def probabilities(logits):
    """Any contact and joint probability of contact exceeding 60 N."""
    hit, severe_if_hit = logits.float().sigmoid().unbind(-1)
    return torch.stack((hit, hit * severe_if_hit), -1)


class FutureRisk(nn.Module):
    """Sensor-only readout and a bounded correction per leg. No IK or map."""
    def __init__(self, memory_dim):
        super().__init__()
        width = memory_dim + 49 + READ_SIZE + 12
        self.predict = nn.Sequential(nn.Linear(width, 96), nn.ELU(), nn.Linear(96, 8))
        self.correct = nn.Sequential(nn.Linear(width, 64), nn.ELU(), nn.Linear(64, 24))
        with torch.no_grad():
            self.predict[-1].bias.copy_(torch.tensor([-3., -1.5] * 4))
            nn.init.zeros_(self.correct[-1].weight)
            nn.init.zeros_(self.correct[-1].bias)
        self.enabled = True

    def forward(self, memory, sensors, evidence, proposal):
        # Use a causal proposal. Never condition on the teacher's label or the
        # finalized future action sequence. Age of each spatial sample is in s.
        xy, confidence, age = evidence.detach().unflatten(-1, (-1, 4)).split((2, 1, 1), -1)
        spatial = torch.cat((xy, confidence, age / TTL), -1).flatten(-2)
        x = torch.cat((memory, sensors, spatial, proposal.detach()), -1)
        logits = self.predict(x).unflatten(-1, (4, 2))
        # Distillation learns the correction directions. Do not let imitation
        # tune the risk logits as an unconstrained control signal.
        p, hard = probabilities(logits.detach()).unbind(-1)
        gates = torch.stack((p - hard, hard), -1)
        moves = self.correct(x).unflatten(-1, (4, 2, 3)).tanh()
        delta = MAX_CORRECTION_RAD * (moves * gates[..., None]).sum(-2).flatten(-2)
        return logits, delta if self.enabled else torch.zeros_like(delta)


def risk_sums(logits, target, valid, scale):
    """Three-class NLL via a contact BCE and a conditional severe-contact BCE.

    scale is the global ratio of valid action samples to complete forecast
    windows. The outer optimizer divides all sums by the action sample count.
    """
    safe = torch.where(valid[..., None, None], logits.float(), 0.)
    labels = target.float()
    hit, severe = F.binary_cross_entropy_with_logits(safe, labels, reduction="none").unbind(-1)
    nll = (hit + severe * labels[..., 0]).mean(-1)
    loss = (nll * valid).sum() * scale
    with torch.no_grad():
        prediction = probabilities(safe)
        mask = valid[..., None, None]
        # Keep this reduction on device, independent of the number of lanes.
        sums = torch.stack((labels, prediction, (prediction - labels).square()))
        sums = (sums * mask).sum((1, 2)) * scale
        metrics = {"future_risk_loss": loss.detach()}
        for j, event in enumerate(("contact", "hard")):
            for i, name in enumerate(("rate", "pred", "brier")):
                key = f"future_{event}_{name}"
                metrics[key] = sums[i, :, j].mean()
                if name != "brier":
                    for leg, value in zip(LEGS, sums[i, :, j].unbind()):
                        metrics[key + "_" + leg] = value
    return loss, metrics


@torch.no_grad()
def forecast_report(prob, peaks, pending, done, fault, *, horizon=HORIZON):
    """Evaluate only the first traversal in each lane. Never count reset ticks twice."""
    usable = pending & ~fault
    targets, complete = future_labels(peaks, usable, done, horizon=horizon)
    # An already loaded leg can trivially predict a continuing hit. Exclude
    # the first tick (no previous measurement) from this stricter diagnostic.
    quiet = torch.zeros_like(peaks, dtype=torch.bool)
    quiet[1:] = (usable & ~done)[..., None][:-1] & (peaks[:-1] <= .5) & (peaks[:-1] >= 0.)
    valid = complete[..., None].expand_as(quiet)
    report = {}
    for key, mask in (("all", valid), ("previously_clear", valid & quiet)):
        y = targets[mask].float()
        p = prob[mask].float()
        result = {"leg_windows": len(y)}
        # Report each leg separately. Do not let rear-wheel errors disappear
        # into the aggregate or use a constant estimated on another cohort.
        if key == "previously_clear":
            truth, pred = targets[..., 1].float(), prob[..., 1].float()
            parts = torch.stack((torch.ones_like(truth), truth, pred, (truth - pred).square()))
            totals = torch.where(mask, parts, 0.).sum((1, 2)).T.cpu().tolist()
            result["hard_by_leg"] = {
                leg: dict(leg_windows=int(n), actual=actual / n, predicted=predicted / n, brier=squared / n)
                for leg, (n, actual, predicted, squared) in zip(LEGS, totals) if n
            }
        if len(y):
            for i, name in enumerate(("contact", "hard")):
                predicted, actual = p[:, i], y[:, i]
                # Ten equal-width bins. Return counts next to probabilities
                # so an empty bin is never read as zero empirical risk.
                bins = (predicted * 10.).long().clamp(0, 9)
                values = torch.stack((torch.ones_like(actual), predicted, actual,
                                      (predicted - actual).square()), -1)
                sums = values.new_zeros(10, 4).index_add_(0, bins, values).cpu()
                n, prediction, hits, squared = sums.double().sum(0).tolist()
                rate = hits / n
                result[name] = dict(predicted=prediction / n, actual=rate, brier=squared / n,
                                    constant_brier=rate * (1. - rate),
                                    bins=[dict(lower=k / 10, count=int(count), predicted=pr / count, actual=a / count)
                                          for k, (count, pr, a, _) in enumerate(sums.tolist()) if count])
        report[key] = result
    return report
