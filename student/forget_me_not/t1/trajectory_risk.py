"""K-Trajectory-Risk. Sparse matched physics supervision at the query tick.

The dense memory still stores only the spatial sole map. Dynamic scores are
conditional on the querying leg, current motion and the *specified* XY/arc.
No simulator outcome, privileged coordinate or future command enters inference.
"""
import torch
from torch.nn import functional as F

from .landing_geometry import PATH_ARMS

QUERIES = len(PATH_ARMS) - 2   # the nominal and repeat are integrity controls
HEADS = ("sole", "leg", "hard")
HARD_N = 60.
MARGIN = .5
RANK_WEIGHT = .2


@torch.no_grad()
def pack_trials(samples, n, start, lane, leg, useful, completed, events, forecast, first):
    """One intervention group per sampled lane, with distinct indices for both arcs.

    Only completed trials can produce a negative. A positive seen in a valid
    prefix is identifiable even if the rest of that particular arm was lost.
    Ordering is only learned between complete outcomes, without censoring.
    """
    g = len(lane)
    if (events.shape != (g, QUERIES + 2, len(HEADS)) or forecast.shape != (g, QUERIES, 4)
            or first.shape != (g, QUERIES + 2, 12)):
        raise ValueError("Expected ten ordered trajectory queries after the two controls")
    y = events[:, 2:]
    complete = completed[:, 2:]
    known = useful[:, 2:, None] & (complete[..., None] | y)
    eligible = complete[..., None] & y
    pairs = (eligible.sum(1) * (complete[..., None] & ~y).sum(1)).sum(0)
    weight = samples.float() / known.sum((0, 1)).clamp_min(1)
    pair_weight = samples.float() / pairs.clamp_min(1)
    index = (start * 4 + leg[:, None]) * QUERIES + torch.arange(QUERIES, device=leg.device)
    values = dict(index=index, target=y & known, weight=weight * known, complete=complete,
                  rank_scale=pair_weight.expand(g, 1, -1), forecast=forecast,
                  first=first[:, 2:])
    result = {}
    for key, x in values.items():
        buf = x.new_zeros(x.shape[1], n, *x.shape[2:])
        buf[:, lane] = x.transpose(0, 1)
        result["traj_" + key] = buf
    return result


def trajectory_sums(logits, batch):
    """Microbatch-invariant likelihood and trainable same-state hinge ranking.

    Summation is over the arm axes ONLY for forming pairs. A hit in one
    environment can never be compared to a safe outcome in another.
    """
    idx = batch["traj_index"]
    y, weight, full = (batch["traj_" + key].detach() for key in ("target", "weight", "complete"))
    lane = torch.arange(idx.shape[1], device=idx.device)
    width = 4 * QUERIES
    raw = logits.flatten(2, 3)[idx // width, lane, idx % width].float()
    z = torch.where(weight > 0, raw, 0.)
    costs = F.binary_cross_entropy_with_logits(z, y.float(), reduction="none")
    bce = (costs * weight).sum((0, 1))
    pos, neg = full[..., None] & y, full[..., None] & ~y
    pairs = pos[:, None] & neg[None, :]
    v5 = "v5_allowed" in batch
    if v5:
        from .foot_rank import RANK_COST, rank_metrics
        pairs &= batch["v5_allowed"].transpose(1, 2)[..., None]
    gap = z[:, None] - z[None, :]
    hinge = (F.relu(MARGIN - gap) * pairs).sum((0, 1))
    rank = (hinge * batch["traj_rank_scale"][0].detach()).sum(0)
    # Keep the overall path budget independent of the number of outputs.
    if v5:
        # BCE remains a per-event likelihood. Only the pairwise term changes weight.
        loss = bce.mean() + RANK_WEIGHT * (rank * rank.new_tensor(RANK_COST)).sum() / sum(RANK_COST)
    else:
        loss = (bce + RANK_WEIGHT * rank).mean()
    with torch.no_grad():
        p = z.sigmoid()
        hit = (gap.sign() + 1.) * .5
        xy = torch.arange(QUERIES, device=z.device) // 2
        height = pairs & (xy[:, None] == xy[None, :])[..., None, None]
        metrics = dict(loss=bce.detach(), rank_loss=rank.detach(), count=(weight > 0).sum((0, 1)),
                       actual=(weight * y).sum((0, 1)), pred=(weight * p).sum((0, 1)),
                       brier=(weight * (y.float()-p).square()).sum((0, 1)),
                       pairs=pairs.sum((0, 1, 2)), correct=(pairs * hit).sum((0, 1, 2)),
                       height_pairs=height.sum((0, 1, 2)), height_correct=(height * hit).sum((0, 1, 2)))
        scores = {"traj_" + head + "_" + name: v[i] for name, v in metrics.items()
                  for i, head in enumerate(HEADS)}
        if v5:
            scores.update(rank_metrics(batch, pairs, hit))
    return loss, scores
