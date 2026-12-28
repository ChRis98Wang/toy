"""Training-only geometry for the causal, future touchdown queries."""
import math

import torch
from torch.nn import functional as F

from .candidate_lock import cell_evidence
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
def label_rollout(batch, task, frequency, *, locked=False, support_only=False, wheel_risk=False,
                  visibility_only=False):
    """Build labels on camera ticks and lift-off, before changing layout.

    True pose only transforms queries to world coordinates for the simulator.
    Locked targets are never used to choose the query centres.
    """
    from t1.foothold_safety import footprint_safe

    pose = batch.pop("query_pose")
    valid = batch["valid"]
    selected = valid & batch["fresh"]
    if support_only:
        # K retains exact per-foot support targets on camera ticks. No teacher
        # point, ranking, visibility veto or lift target is defined for K.
        if locked:
            raise ValueError("Support-only labels cannot train a locked selection")
    else:
        held = batch.pop("candidate_world")
        lift = _liftoff(batch["proprio"], batch["swing"], frequency) & valid[..., None]
        selected |= lift.any(-1)
        goal = pose.new_zeros(valid.numel(), 4, 2)
    rows = selected.flatten().nonzero().flatten()
    clear = valid.new_zeros(valid.numel(), 4, CELLS)
    if locked or visibility_only:
        # One signed byte per cell for the rollout. Distances below are
        # computed only on compacted camera/lift rows, in bounded chunks.
        visible = torch.zeros_like(clear, dtype=torch.int8)
        near_goal = valid.new_zeros(valid.numel(), 4)
    terrain = pose.new_zeros(valid.numel(), 324)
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
        support = footprint_safe(task, points, rotation)
        if wheel_risk:
            from .wheel_geometry import wheel_clear
            # Retain the original tire margin as a conservative support gate.
            support[:, 2:] &= wheel_clear(task, points[:, 2:], rotation)
        clear[ids] = support
        patch = world[:, :, None] + (task.patch @ yaw.mT)[:, None]
        terrain[ids] = task.hm.query(patch).flatten(-2)
        if not support_only:
            goal[ids] = (held.flatten(0, 1)[ids] - world) @ yaw
        if locked or visibility_only:
            coverage = cell_evidence(batch["foot_read"].flatten(0, 1)[ids], local, task.candidates)
            visible[ids] = coverage.sign().to(torch.int8)
        if locked:
            # Do not invent a distant substitute for a hidden teacher target.
            # The closest supported clear centre must be within one grid pitch.
            d2 = (task.candidates - goal[ids, :, None]).square().sum(-1)
            near_goal[ids] = (clear[ids] & (coverage > 0.) & (d2 <= .030**2)).any(-1)
    if locked or visibility_only:
        batch["candidate_visible"] = visible.view(*valid.shape, 4, CELLS)
    if locked:
        batch["candidate_near_goal"] = near_goal.view(*valid.shape, 4)
    if not support_only:
        batch.update(liftoff=lift, candidate_goal=goal.view(*valid.shape, 4, 2))
    batch.update(candidate_clear=clear.view(*valid.shape, 4, CELLS), terrain_target=terrain.view(*valid.shape, 324))
    return rows.numel()


def candidate_weights(batch, samples):
    """Normalize once across the rollout, independent of packed lane splits."""
    lift = batch["liftoff"]
    query = batch["valid"][..., None] & (batch["fresh"][..., None] | lift)
    goal = batch["candidate_goal"]
    planned = lift & query & batch["foothold_valid"] & torch.isfinite(goal).all(-1)
    if "plan_consistent" in batch:
        planned &= batch["plan_consistent"]
    if "candidate_visible" in batch:
        visible = batch["candidate_visible"]
        observed = visible.gt(0).any(-1)
        query &= visible.ne(0).any(-1)
        planned &= observed & batch["candidate_near_goal"]
    else:
        observed = observed_legs(batch["foot_read"])
        planned &= observed & batch["candidate_clear"].any(-1)
    if "ppo_lane" in batch:
        # Preserve the support/visibility gate on difficult lift decisions.
        planned = planned.float() * (1. + batch["precontact"] + batch["prehard"])[..., None]
    return dict(query_observed=observed, query_weight=query.float() * (samples / query.sum().clamp_min(1)),
                launch_weight=planned.float() * (samples / planned.sum().clamp_min(1)))


def candidate_sums(out, batch, xy, *, imitation_scale=1.):
    """Classify geometry, then rank the clear cell nearest the locked plan."""
    query, launch = batch["query_weight"], batch["launch_weight"]
    clear = batch["candidate_clear"]
    visibility = batch.get("candidate_visible")
    known = query[..., None] > 0
    eligible = clear
    if visibility is not None:
        known = known & (visibility != 0)
        eligible = clear & (visibility > 0)
    logits = torch.where(known, out["candidate_logits"], 0.)
    bce = F.binary_cross_entropy_with_logits(logits, (~clear).float(), reduction="none")
    if visibility is not None:
        per_leg = (bce * known).sum(-1) / known.sum(-1).clamp_min(1)
    else:
        per_leg = bce.mean(-1)
    bce = (query * per_leg).sum()
    goal = torch.where(launch[..., None] > 0, batch["candidate_goal"], 0.)
    distance = (xy - goal.unsqueeze(-2)).square().sum(-1)
    label = distance.masked_fill(~eligible, torch.inf).argmin(-1)
    scores = out["candidate_scores"]
    if visibility is not None:
        # Apply the same feasible set as online selection. All-hidden rows
        # have no CE target and must receive finite logits before softmax.
        scores = scores.masked_fill(visibility <= 0, -torch.inf)
    scores = torch.where(launch[..., None] > 0, scores, 0.)
    rank = F.cross_entropy(scores.reshape(-1, CELLS), label.flatten(), reduction="none")
    rank = (launch * rank.view_as(launch)).sum()
    with torch.no_grad():
        chosen = out["candidate_index"].unsqueeze(-1)
        safe = clear.gather(-1, chosen).squeeze(-1)
        error = distance.gather(-1, chosen).squeeze(-1).sqrt() * 100.
        observed = batch["query_observed"]
        issued = query > 0
        if visibility is not None:
            issued = batch["liftoff"] & batch["valid"][..., None] & observed
        stats = dict(candidate_bce=bce.detach(), candidate_rank_loss=rank.detach(),
                     candidate_count=issued.sum(), candidate_safe_count=(issued & safe).sum(),
                     foot_query_count=(issued & observed).sum(),
                     candidate_plan_count=(launch > 0).sum(), candidate_error_cm=(error * (launch > 0)).sum())
        if visibility is not None:
            stats.update(candidate_lift_count=(batch["liftoff"] & batch["valid"][..., None]).sum(),
                         candidate_available_count=issued.sum())
    loss = BCE_WEIGHT * bce
    if imitation_scale:
        loss = loss + imitation_scale * RANK_WEIGHT * rank
    return loss, stats
