"""Additional timing supervision on deterministic student trajectories only."""

import torch
from torch.nn import functional as F

from .lead_warning import BINS, _cross_lane_budget, _weighted_log_loss
from .risk_windows import MS, STEPS

VERSION = "toy_hazard_v1"
WEIGHT = 0.01
REAR_FACTOR = 2.0


@torch.no_grad()
def weights(y, complete, samples, team=None):
    """Normalize each interval/event once over all deterministic legs and workers.

    y is cumulative, with transitions after terminal treated as absorbing.
    At each boundary condition on survival of the SAME threshold. A soft
    contact does not remove a leg from the population at risk of a hard hit.
    """
    at_risk = complete[:, :, 2:, None, None] & ~y[:, :, 1:3]
    w = at_risk.float()
    w[..., 2:, :] *= REAR_FACTOR
    denom = w.sum((0, 1, 3))
    # update_student divides by local samples, then averages rank gradients.
    if team is not None:
        denom = team.summed(denom)
        samples *= team.size
    return w * (samples / (4.0 * denom.clamp_min(1.0)))[:, None, :]


def loss_sum(prob, y, weight):
    """Conditional first-crossing hazard, never an extra inference input."""
    valid = weight > 0.0
    start = torch.where(valid, prob[:, :, 1:3].float(), 0.0)
    end = torch.where(valid, prob[:, :, 2:].float(), 0.0)
    hazard = (end - start) / (1.0 - start).clamp_min(1.0e-6)
    # The weighted loss corrects log odds so a rare positive carries extra
    # gradient without defining an inflated probability as the target.
    return (weight * _weighted_log_loss(hazard, y[:, :, 2:])).sum()


@torch.no_grad()
def report(mass, y, complete, done, team=None):
    """Assess issued scores only. Require an unbroken, contact-free lead.

    A soft touch after the boundary followed by a hard impact in the same
    interval qualifies for BOTH event types. Bins split on entire lanes.
    Aggregate counts across GPUs before fitting cutoffs or computing AP.
    """
    if mass.shape != (*done.shape, 2, 4, 2):
        raise ValueError("Expected issued toy onset scores [time,lane,interval,leg,event]")
    alive = []
    for start in STEPS[1:3]:
        ends = F.pad(done, (0, 0, 0, start - 1), value=True)
        alive.append(~ends.unfold(0, start, 1).any(-1))
    mask = (torch.stack(alive, -1) & complete[:, :, 2:])[..., None]
    mask = mask & ~y[:, :, 1:3, :, 0]
    keep = mask[..., None].expand_as(mass)
    event = y[:, :, 2:] & keep
    score = torch.where(keep, mass.float(), 0.0).clamp(0.0, 1.0)
    fold = torch.arange(done.shape[1], device=done.device) % 2
    bucket = (score.sqrt() * BINS).long().clamp_max_(BINS - 1)
    bucket += fold[None, :, None, None, None] * BINS

    # [interval, front/rear, event, total/positive, fold, bin].
    def rows(x):
        return x.unflatten(3, (2, 2)).permute(2, 3, 5, 0, 1, 4).flatten(3)

    index = rows(bucket)
    counts = torch.stack((rows(keep), rows(event)), -2).float()
    hist = counts.new_zeros(2, 2, 2, 2, 2 * BINS)
    hist.scatter_add_(-1, index.unsqueeze(-2).expand_as(counts), counts)
    ss = rows((score - event.float()).square()).sum(-1, keepdim=True)
    packet = torch.cat((hist.flatten(-2), ss), -1)
    if team is not None:
        packet = team.summed(packet)
    packet = packet.cpu()
    result = {}
    for i, start_ms in enumerate(MS[1:3]):
        for j, name in enumerate(("contact", "hard")):
            for scope, row in (("", packet[i, :, j].sum(0)), ("rear_", packet[i, 1, j])):
                prefix = f"toy_{start_ms}_{MS[i + 2]}_{scope}{name}_"
                folds = row[:-1].reshape(2, 2, BINS).flip(-1)
                total, hits = folds.sum(1)
                n, pos = int(total.sum()), int(hits.sum())
                result[prefix + "samples"] = n
                result[prefix + "positives"] = pos
                if n:
                    result[prefix + "brier"] = float(row[-1]) / n
                if 0 < pos < n:
                    precision = hits.cumsum(0) / total.cumsum(0).clamp_min(1.0)
                    result[prefix + "ap"] = float((precision * hits).sum()) / pos
                    _cross_lane_budget(result, folds, prefix=prefix + "cross01_")
    return result
