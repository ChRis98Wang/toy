"""Validation and optional discrete trajectory preference for standalone PPO.

A fork is an open-loop intervention on a ten-command tape. The actor issues
only one command now. Never regress the ten future commands on stale states
or pretend the simulator/argmin supplies a differentiable action gradient.
"""
import math

import torch
from torch.nn import functional as F

from .trajectory_risk import HEADS, QUERIES

LAYOUTS = 8
ROLLOUTS = 8
GUIDE_WEIGHT = .01
MIN_GAP = .02
TEMPERATURE_RAD = .05
# Frozen composite risk is an ordering score, not a union probability.
COST = (1., 1., 2.)


def _visible(batch):
    issued = batch["traj_forecast"].detach()
    p = issued[..., :3].float()
    valid = (batch["traj_complete"] & (issued[..., 3] == 1.)
             & ((p >= 0.) & (p <= 1.)).all(-1))
    return torch.where(valid[..., None], p, 0.), valid


def _score(p):
    return (p * p.new_tensor(COST)).sum(-1) / sum(COST)


@torch.no_grad()
def evidence(batch):
    """Sufficient statistics on issued, visible, complete held-out interventions."""
    p, valid = _visible(batch)
    y = batch["traj_target"]
    keep = valid[..., None]
    # Compare to collapsing all visible alternatives of this very same leg
    # to their mean score. No labels are used to fit the baseline.
    collapsed = p.sum(0, keepdim=True) / keep.sum(0, keepdim=True).clamp_min(1)
    gain = ((collapsed-y.float()).square() - (p-y.float()).square()) * keep
    out = {"trials": valid.sum(), "groups": valid.any(0).sum()}

    allowed = None
    if "v5_allowed" in batch:
        from .foot_rank import FEET
        from .trajectory_guard import scores
        # Per-foot state votes match the online gate, but are from holdout only.
        foot = scores(batch)
        for idx, name in enumerate(FEET):
            out[name + "_groups"] = foot[2+idx]
            out[name + "_wins"] = foot[6+idx]
        allowed = batch["v5_allowed"].transpose(1, 2)

    def compare(key, yes, no, delta, eligibility=allowed):
        pairs = yes & no
        if eligibility is not None:
            pairs &= eligibility
        out[key + "_n"] = pairs.sum()
        out[key + "_correct"] = ((delta.sign() + 1.) * .5 * pairs).sum()

    for i, name in enumerate(HEADS):
        pos, neg = valid & y[..., i], valid & ~y[..., i]
        compare(name, pos[:, None], neg[None, :], p[:, None, :, i] - p[None, :, :, i])
        out[name + "_gain"] = gain[..., i].sum()
    score = _score(p)
    hit = valid & y.any(-1)
    safe = valid & ~hit
    compare("combined", hit[:, None], safe[None, :], score[:, None] - score[None, :])
    delta = score[::2] - score[1::2]
    even = torch.arange(0, QUERIES, 2, device=p.device)
    compare("raised_safer", hit[::2], safe[1::2], delta,
            None if allowed is None else allowed[even, even+1])
    compare("base_safer", hit[1::2], safe[::2], -delta,
            None if allowed is None else allowed[even+1, even])
    return out


def decide(rows):
    """Fail closed on small samples, collapsed rankings, height priors or one lucky layout."""
    if not rows or len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("Require independent trajectory validation layouts")
    report = {}
    failed = []
    if len(rows) < LAYOUTS:
        failed.append("layouts")

    def total(k):
        value = sum(r[k] for r in rows)
        if not math.isfinite(value):
            raise ValueError("Non-finite validation statistic " + k)
        return value

    if "fl_groups" in rows[0]:
        from .foot_rank import FEET, VERSION
        report["v5_foot_rank"] = VERSION
        for foot in FEET:
            groups, votes = total(foot + "_groups"), total(foot + "_wins")
            report[foot] = dict(groups=groups, order=votes/groups if groups else None)
            if groups < 8 or votes <= .5 * groups:
                failed.append("foot_" + foot)
    report["trials"] = total("trials")
    report["groups"] = total("groups")
    for name in (*HEADS, "combined", "raised_safer", "base_safer"):
        n = total(name + "_n")
        correct = total(name + "_correct")
        a = correct / max(n, 1)
        report[name] = dict(pairs=n, concordance=a if n else None)
        if n < 64 or a < .55:
            failed.append(name)
        if name in HEADS:
            gain = total(name + "_gain") / max(report["trials"], 1)
            report[name]["brier_gain_over_collapsed"] = gain
            if gain <= 0.:
                failed.append(name + "_gain")
    wins = sum(r["combined_correct"] > .5*r["combined_n"] for r in rows)
    report["layouts_above_chance"] = wins
    if wins < .75 * len(rows):
        failed.append("layout_consistency")
    return dict(passed=not failed, failed=failed, summary=report, layouts=rows)


def holdout_seeds(cfg, args, start, workers):
    """Reserve a disjoint block, including all ranks and the distilled seed range."""
    count = math.ceil(LAYOUTS / workers) * workers
    seeds = range(19000000 + start * 16, 19000000 + start * 16 + count)
    # At most one new layout per training iteration. Keep even this loose
    # upper bound out of the verification block.
    ranges = [(cfg["seed"] + r*1000003, cfg["seed"] + r*1000003 + cfg["mixed_schedule"]["end"])
              for r in range(cfg.get("distill_world_size", 1))]
    ranges += [(args.seed + r*1000003, args.seed + r*1000003 + args.iters) for r in range(workers)]
    if seeds[-1] >= 2**31 or any(a <= seeds[-1] and b >= seeds[0] for a, b in ranges):
        raise ValueError("Trajectory holdout overlaps a training seed range")
    return seeds


@torch.no_grad()
def verify(seeds, team, rollout):
    """No optimizer, gradient, stored training batch, or externally supplied approval."""
    rows = []
    rank, size = (team.rank, team.size) if team else (0, 1)
    for index in range(rank, len(seeds), size):
        sums = {}
        for step in range(ROLLOUTS):
            for key, value in evidence(rollout(seeds[index], step)).items():
                sums[key] = sums.get(key, 0.) + value
        values = [seeds[index], *torch.stack(list(sums.values())).tolist()]
        for sample in (team.gather(values) if team else [values]):
            rows.append(dict(zip(("seed", *sums), sample, strict=True)))
    return decide(rows)


@torch.no_grad()
def preferences(batch):
    """One physically confirmed pair for each eligible deterministic decision.

    Choose the clearest predicted difference *among* completed discordant
    trials. A different first issued command is required for useful credit.
    Limit preferences to changes in the queried leg's three actuated joints.
    """
    p, valid = _visible(batch)
    target = batch["traj_target"]
    safe = valid & ~target.any(-1)
    hit = valid & target.any(-1)
    score = _score(p)
    first = batch["traj_first"].float().detach()
    lane = torch.arange(first.size(1), device=first.device)
    tick_leg = batch["traj_index"][0] // QUERIES
    tick, leg = tick_leg // 4, tick_leg % 4
    q = first.unflatten(-1, (4, 3))[:, lane, leg]
    gap = score[None, :] - score[:, None]
    distinct = (q[:, None] - q[None, :]).norm(dim=-1) > 1.e-4
    finite = torch.isfinite(first).all(-1)
    usable = ((safe & finite)[:, None] & (hit & finite)[None, :] & distinct & (gap >= MIN_GAP))
    # Reject "safer" transfers that shift a toy hit or increase the
    # peak on another limb, even though only this leg is being trained.
    other = batch["traj_other_peak"]
    usable &= (other[:, None] <= other[None, :]).all(-1)
    gap, best = gap.masked_fill(~usable, 0.).flatten(0, 1).max(0)
    ok = ((gap > 0.) & batch["valid"][tick, lane] & ~batch["takeover"][tick, lane]
          & ~batch["ppo_lane"][tick, lane])
    mask = torch.zeros_like(batch["valid"])
    mask[tick, lane] = ok
    return dict(action_guide=mask, pref_tick=tick[None], pref_leg=leg[None],
                pref_gap=torch.where(ok, gap, 0.)[None],
                pref_safe=torch.where(ok[:, None], q[best // QUERIES, lane], 0.)[None],
                pref_hit=torch.where(ok[:, None], q[best % QUERIES, lane], 0.)[None])


def preference_sum(command, batch):
    """Bradley-Terry preference on the *live* bounded command, in radians."""
    lane = torch.arange(command.size(1), device=command.device)
    t, leg = batch["pref_tick"][0], batch["pref_leg"][0]
    q = command.unflatten(-1, (4, 3))[t, lane, leg].float()
    q = torch.where(batch["action_guide"][t, lane, None], q, 0.)
    safe, hit = batch["pref_safe"][0].detach(), batch["pref_hit"][0].detach()
    # Signed distance from the equal-cost plane. Unlike a difference of
    # raw distances this still has a gradient beyond the colliding command.
    direction = F.normalize(hit - safe, dim=-1)
    relative = ((q - .5 * (safe + hit)) * direction).sum(-1)
    return (batch["pref_gap"][0].detach() * F.softplus(relative / TEMPERATURE_RAD)).sum()
