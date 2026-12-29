"""V5 training-only four-foot toy contact ranking. No extra student inputs."""
import torch

from .sole_field import CONTACT_N
from .trajectory_risk import HARD_N, QUERIES

VERSION = "foot_toy_200ms_v1"
FEET = ("fl", "fr", "rl", "rr")
RANK_COST = (3., 1., 2.)  # FOOT, whole leg, hard. Not BCE or the action readout.


@torch.no_grad()
def balanced_sources(eligible, rng, groups):
    """Stratify unique source worlds without changing the physics budget.

    One random eligible early-swing leg per world. Interleave the four strata,
    refilling from other available legs before allowing inactive padding.
    """
    scores = torch.rand(eligible.shape, device=eligible.device, generator=rng)
    best, foot = (scores + 2. * eligible).max(-1)
    order = best.argsort(descending=True)
    which = foot[order, None] == torch.arange(4, device=eligible.device)
    position = ((which.cumsum(0) - 1) * which).sum(-1)
    valid = best[order] >= 2.
    key = (best[order] - 2.) - position.float()
    chosen = order[key.masked_fill(~valid, -torch.inf).topk(groups).indices]
    return chosen, foot[chosen], best[chosen] >= 2.


@torch.no_grad()
def parity(batch, trial, anchor, lane, prefix):
    """The control pair and the live trajectory must agree on *all* four feet.

    Check toy contacts and hard impacts on every usable tick. The old parity
    check alone only certifies the target leg, not the other three limbs.
    """
    same = live = torch.ones_like(prefix)
    for name in ("foot_toy_peak_n", "sole_toy_peak_n", "leg_toy_peak_n"):
        a, b = trial[name][:, :, :2].unbind(2)
        ref = batch[name][anchor, lane]
        def matches(x):
            return ((torch.isfinite(x) & (x >= 0.)) & torch.isfinite(a) & (a >= 0.)
                    & ((a > CONTACT_N) == (x > CONTACT_N))
                    & ((a > HARD_N) == (x > HARD_N))).all(-1)
        same = same & matches(b)
        live = live & matches(ref)
    return (~prefix | same).all(0), (~prefix | live).all(0)


@torch.no_grad()
def valid_comparisons(trial, leg, alive, complete, events, n, lane):
    """Store [hit arm, lane, lower-risk arm] to keep lane replay slicing intact."""
    from .foot_transfer import transfer_guard
    allowed = transfer_guard(trial, leg, alive, complete)
    hard = events[:, 2:, 2]
    # A foot that avoids a toy by striking it hard with the axle is no win.
    allowed &= hard[:, :, None] | ~hard[:, None, :]
    buf = allowed.new_zeros(QUERIES, n, QUERIES)
    buf[:, lane] = allowed.transpose(0, 1)
    return buf


def leg_ids(batch):
    return (batch["traj_index"][0] // QUERIES) % 4


def pair_mask(batch):
    y, complete = batch["traj_target"], batch["traj_complete"]
    pos = complete[..., None] & y
    neg = complete[..., None] & ~y
    return (pos[:, None] & neg[None, :]) & batch["v5_allowed"].transpose(1, 2)[..., None]


@torch.no_grad()
def rank_scales(batch, normalizer, team=None):
    """Normalize once before replay. DDP averages gradients over all ranks."""
    per_lane = pair_mask(batch).sum((0, 1)).float()
    legs = leg_ids(batch)
    selector = legs[:, None] == torch.arange(4, device=legs.device)
    counts = (per_lane[:, None, :] * selector[..., None]).sum(0)
    if team is not None:
        counts = team.summed(counts)
        normalizer = normalizer * team.size
    active = (counts > 0.).sum(0).clamp_min(1)
    scale = normalizer / (active * counts.clamp_min(1.))
    return scale.masked_fill(counts == 0, 0.)[legs][None]


@torch.no_grad()
def rank_metrics(batch, pairs, hit):
    """Sums, never mean of chunk rates. Ties receive half a win."""
    good = pairs[..., 0]
    full = batch["traj_complete"]
    yes = full & batch["traj_target"][..., 0]
    total = (yes[:, None] & (full & ~yes)[None, :]).sum()
    masks = leg_ids(batch)[:, None] == torch.arange(4, device=full.device)
    counts = (good.sum((0, 1))[:, None] * masks).sum(0)
    wins = ((good * hit[..., 0]).sum((0, 1))[:, None] * masks).sum(0)
    out = dict(v5_veto_pairs=total - counts.sum())
    for idx, foot in enumerate(FEET):
        out[f"v5_{foot}_pairs"] = counts[idx]
        out[f"v5_{foot}_correct"] = wins[idx]
    return out


@torch.no_grad()
def live_metrics(batch):
    force = batch["foot_toy_peak_n"]
    valid = (batch["valid"] & ~batch["takeover"] & ~batch["ppo_lane"])[..., None]
    valid = valid & torch.isfinite(force) & (force >= 0.)
    out = {}
    for key, mask in (("steps", valid), ("hit_steps", valid & (force > CONTACT_N)),
                      ("hard_steps", valid & (force > HARD_N))):
        counts = mask.sum((0, 1))
        out.update({f"v5_{f}_{key}": counts[i] for i, f in enumerate(FEET)})
    return out
