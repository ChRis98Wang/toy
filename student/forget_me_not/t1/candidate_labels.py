"""Training-only geometry for the causal, future touchdown queries."""
import math

import torch
from torch.nn import functional as F

from .candidate_risk import CELLS, observed_legs
from .foot_memory import touchdown_centres
from .gait import DT

# Bound the largest pairwise footprint scratch allocation independently of
# num_envs and rollout length. No scene queries inside the 50 Hz student.
QUERY_CHUNK = 2048
BCE_WEIGHT = .02
RANK_WEIGHT = .01


def _liftoff(proprio, swing, frequency):
    """Teacher swing mask is for command t+1. Use phase t even at chunk edges."""
    phase = torch.atan2(proprio[..., -2], proprio[..., -1]) / math.tau
    a, b = (phase - .05).remainder(1.), (phase + .45).remainder(1.)
    prior = torch.stack((a, b, b, a), -1)
    return swing & (prior >= 1. - DT * frequency - 1.e-6)


def _rotation(heading):
    c, s = F.normalize(heading, dim=-1).unbind(-1)
    z = torch.zeros_like(c)
    return torch.stack((c, -s, z, s, c, z, z, z, torch.ones_like(c)), -1).reshape(-1, 3, 3)


@torch.no_grad()
def label_rollout(batch, task, frequency):
    """Build labels on camera ticks and lift-off, before changing layout.

    True pose only transforms queries to world coordinates for the simulator.
    Locked targets are never used to choose the query centres.
    """
    from t1.foothold_safety import footprint_safe

    pose = batch.pop("query_pose")
    held = batch.pop("candidate_world")
    valid = batch["valid"]
    lift = _liftoff(batch["proprio"], batch["swing"], frequency) & valid[..., None]
    selected = valid & (batch["fresh"] | lift.any(-1))
    rows = selected.flatten().nonzero().flatten()
    clear = valid.new_zeros(valid.numel(), 4, CELLS)
    terrain = pose.new_zeros(valid.numel(), 324)
    goal = pose.new_zeros(valid.numel(), 4, 2)
    # Compact before the expensive geometry. One index list per rollout,
    # no host transfers for individual legs, examples or control ticks.
    for start in range(0, rows.numel(), QUERY_CHUNK):
        ids = rows[start:start + QUERY_CHUNK]
        p, heading, step = pose.flatten(0, 1)[ids].split((2, 2, 3), -1)
        rotation = _rotation(heading)
        yaw = rotation[:, :2, :2]
        local = touchdown_centres(batch["proprio"].flatten(0, 1)[ids], step, frequency)
        world = p[:, None] + local @ yaw.mT
        points = world[:, :, None] + (task.candidates @ yaw.mT)[:, None]
        clear[ids] = footprint_safe(task, points, rotation)
        patch = world[:, :, None] + (task.patch @ yaw.mT)[:, None]
        terrain[ids] = task.hm.query(patch).flatten(-2)
        goal[ids] = (held.flatten(0, 1)[ids] - world) @ yaw
    batch.update(liftoff=lift, candidate_clear=clear.view(*valid.shape, 4, CELLS),
                 candidate_goal=goal.view(*valid.shape, 4, 2), terrain_target=terrain.view(*valid.shape, 324))
    return rows.numel()


def candidate_weights(batch, samples):
    """Normalize once across the rollout, independent of packed lane splits."""
    lift = batch["liftoff"]
    query = batch["valid"][..., None] & (batch["fresh"][..., None] | lift)
    goal = batch["candidate_goal"]
    planned = lift & query & batch["foothold_valid"] & torch.isfinite(goal).all(-1)
    observed = observed_legs(batch["foot_read"])
    planned &= observed & batch["candidate_clear"].any(-1)
    return dict(query_observed=observed, query_weight=query.float() * (samples / query.sum().clamp_min(1)),
                launch_weight=planned.float() * (samples / planned.sum().clamp_min(1)))


def candidate_sums(out, batch, xy):
    """Classify geometry, then rank the clear cell nearest the locked plan."""
    query, launch = batch["query_weight"], batch["launch_weight"]
    clear = batch["candidate_clear"]
    logits = torch.where(query[..., None] > 0, out["candidate_logits"], 0.)
    bce = F.binary_cross_entropy_with_logits(logits, (~clear).float(), reduction="none")
    bce = (query * bce.mean(-1)).sum()
    goal = torch.where(launch[..., None] > 0, batch["candidate_goal"], 0.)
    distance = (xy - goal.unsqueeze(-2)).square().sum(-1)
    label = distance.masked_fill(~clear, torch.inf).argmin(-1)
    scores = torch.where(launch[..., None] > 0, out["candidate_scores"], 0.)
    rank = F.cross_entropy(scores.reshape(-1, CELLS), label.flatten(), reduction="none")
    rank = (launch * rank.view_as(launch)).sum()
    with torch.no_grad():
        chosen = out["candidate_index"].unsqueeze(-1)
        safe = clear.gather(-1, chosen).squeeze(-1)
        error = distance.gather(-1, chosen).squeeze(-1).sqrt() * 100.
        observed = batch["query_observed"]
        stats = dict(candidate_bce=bce.detach(), candidate_rank_loss=rank.detach(),
                     candidate_count=(query > 0).sum(), candidate_safe_count=((query > 0) & safe).sum(),
                     foot_query_count=((query > 0) & observed).sum(),
                     candidate_plan_count=(launch > 0).sum(), candidate_error_cm=(error * (launch > 0)).sum())
    return BCE_WEIGHT * bce + RANK_WEIGHT * rank, stats
