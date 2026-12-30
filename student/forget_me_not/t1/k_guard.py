"""Trust checks for joint actions and optional stochastic foothold choices."""
import math

import torch

from .distill_ppo import _log_prob
from .kl_recovery import KLRejected


def separate_risk_group(optimizer, model):
    """Move only prediction heads. Keep Adam moments keyed by the original parameters."""
    actor = optimizer.param_groups[0]
    heads = set(model.future_risk.parameters()) | set(model.risk_field.parameters())
    risk = [p for p in actor["params"] if p in heads]
    if not heads or set(risk) != heads:
        raise ValueError("K-Motion expects both risk heads in the original actor group")
    actor["params"] = [p for p in actor["params"] if p not in heads]
    optimizer.add_param_group(dict(params=risk, lr=actor["lr"], k_role="risk"))


@torch.no_grad()
def exact_sum(mean, issued, mask, std):
    """Sum over on-policy samples and joints for equal diagonal Gaussians."""
    if mean.shape != issued.shape or mean.shape[:-1] != mask.shape or mask.dtype != torch.bool:
        raise ValueError("K guard needs the issued mean and a matching PPO mask")
    delta = torch.where(mask[..., None], mean.float() - issued.float(), 0.)
    return delta.square().sum() * (.5 / std**2)


@torch.no_grad()
def point_exact_sum(out, batch, mask):
    """Sum KL(old || new) over eligible categorical draws in the PPO rollout."""
    old = batch["issued_point_logprobs"]
    new = out["point_logprobs"]
    active = batch["point_active"]
    if (old.shape != new.shape or old.shape[:-1] != active.shape or active.shape != (*mask.shape, 4)
            or active.dtype != torch.bool or mask.dtype != torch.bool):
        raise ValueError("Expected matching per-leg distributions and PPO mask")
    # Infeasible cells have log p = -inf. Exclude them before subtraction.
    # Losing any formerly feasible cell still produces a non-finite KL,
    # rejecting the proposal. No terms from deterministic or invalid lanes.
    keep = (active & mask[..., None])[..., None] & (old != -torch.inf)
    old = torch.where(keep, old.float(), 0.)
    new = torch.where(keep, new.float(), 0.)
    return (old.exp() * (old - new)).sum(-1).clamp_min_(0.).sum()


@torch.no_grad()
def measure(model, initial, data, chunks, n, ppo, replay, *, guided=0):
    """Replay the actual observations, cache reads, history and reset boundaries."""
    totals = initial.new_zeros(4 if guided else 3, dtype=torch.float32)
    for rows, frames, cuts in chunks:
        batch = {key: value[:, rows] for key, value in data.items()}
        proposal = replay(model, initial[rows], batch, frames, cuts)
        locked = "point_active" in batch
        if locked and ("issued_point_logprobs" not in batch or not isinstance(proposal, dict)):
            raise ValueError("Locked PPO guard requires issued and replayed point distributions")
        mean = proposal["mean"] if locked else proposal
        mask = batch["ppo_mask"]
        exact = exact_sum(mean, batch["issued_mean"], mask, ppo.std)
        logp = _log_prob(mean, batch["action"], ppo.std)
        if locked:
            # Exact categorical term plus conditional joint KL evaluated
            # at the actual sampled locks. No new decisions during replay.
            exact += point_exact_sum(proposal, batch, mask)
            logp += proposal["point_logp"]
        log_ratio = torch.where(mask, logp - batch["logp"], 0.)
        delta = torch.expm1(log_ratio)
        metrics = [exact, (delta - log_ratio).sum(), (delta.abs() > ppo.clip).sum()]
        if guided:
            greedy = batch["action_guide"]
            metrics.append(exact_sum(mean, batch["issued_mean"], greedy, ppo.std) * (n / guided))
        totals.add_(torch.stack(metrics))
    return (totals / n).tolist()


def _shrink(params, before, ratio):
    if params:
        torch._foreach_lerp_(params, [before[p] for p in params], 1. - ratio)


class _MotionTrials:
    """Probe actor, odometry and risk in order, with the existing replay budget.

    If an isolated shrink fails to reduce KL by even 10%, try the next group
    without penalising the previous one. The response is only a search hint:
    the new combination must still pass all replays. Keep at most one group's
    proposed weights for exact restoration, including very small trial ratios.
    """

    def __init__(self, groups, budget):
        self.budget = budget
        self.groups = [[p for p in g["params"] if p.grad is not None] for g in groups]
        self.scales = [1., 1., 1.]
        self.saved = None
        self.info = dict(ppo_actor_probe_restored=False, ppo_odo_probe_restored=False)

    def probe(self, index, before, kl):
        if index == 0:
            self.reference = kl
            # When even 5% of base LR overshoots, target more of the available
            # KL budget rather than repeatedly halving it at the proposal floor.
            self.ratio = math.sqrt(self.budget / kl)
        else:
            name = "actor" if index == 1 else "odo"
            if kl >= .9 * self.reference:
                if self.saved:
                    torch._foreach_copy_(self.groups[index - 1], self.saved)
                self.scales[index - 1] = 1.
                self.info[f"ppo_{name}_probe_restored"] = True
            else:
                self.reference = kl
            self.saved = None
        params = self.groups[index]
        if index + 1 < len(self.groups):
            self.saved = [p.clone() for p in params]
        _shrink(params, before, self.ratio)
        self.scales[index] = self.ratio


@torch.no_grad()
def guarded_step(optimizer, check, target, *, retries=3, motion_k=False, audit=None):
    """Take a single Adam step. Backtrack its displacement, never its moment clock.

    Cached replay covers every PPO action. Periodically rebuild the sampled
    histories too. Either measurement can reject the proposed displacement.
    Try shrinking actor alone, then odometry, then the prediction heads.
    """
    groups = optimizer.param_groups
    risk = next((g for g in groups if g.get("k_role") == "risk"), None)
    controlled = (groups[0], groups[2]) if risk is None else (groups[0], groups[2], risk)
    if audit is not None:
        baseline = audit()
        if not math.isfinite(baseline) or baseline < 0.:
            raise FloatingPointError("Invalid K-Motion history KL before Adam")
        if baseline > min(1.e-4, .01 * target):
            raise KLRejected(f"K-Motion rebuilt history mismatch before Adam (KL {baseline:g})",
                             "history_before", ppo_rejected_kl=baseline, ppo_rebuilt_kl_before=baseline)
    params = [p for group in groups for p in group["params"] if p.grad is not None]
    policy = [p for group in controlled for p in group["params"] if p.grad is not None]
    before = {p: p.detach().clone() for p in params}
    # Restore lazy state creation and steps too, even on failed replay.
    state = {p: {k: v.clone() if torch.is_tensor(v) else v for k, v in optimizer.state[p].items()}
             for p in params if p in optimizer.state}
    previous = groups[0].get("k_lr_factor", 1.)
    constrained = motion_k and previous <= .05
    trials = _MotionTrials(controlled, (.75 if constrained else .5) * target) if motion_k else None
    scale = odo_scale = risk_scale = 1.
    try:
        optimizer.step()
        for attempt in range(retries + 1):
            cached, approx, clip, *guided = check()
            rebuilt = audit() if audit is not None else 0.
            if not all(map(math.isfinite, (cached, approx, clip, rebuilt, *guided))) or min(cached, rebuilt, *guided) < 0.:
                raise FloatingPointError("Non-finite K policy replay after Adam")
            kl = max(cached, rebuilt, *guided)
            if not attempt:
                proposed = kl
                first_rebuilt = rebuilt
            if motion_k and attempt == 1:
                trials.info["ppo_actor_probe_kl"] = kl
            if kl <= target:
                # Aim below the limit, keeping headroom for the next rollout.
                factor = previous * scale
                desired = (.75 if constrained else .6) * target
                adjustment = min(1.30 if motion_k else 1.10, math.sqrt(desired / max(kl, 1.e-12)))
                if motion_k and trials.info["ppo_actor_probe_restored"] and scale == 1.:
                    adjustment = max(1., adjustment)
                # Floors apply only to the *next proposal*. Never clamp a
                # displacement before its acceptance or skip the KL check.
                floor = (.005 if constrained else .05) if motion_k else .01
                factor = min(1., max(floor, factor * adjustment))
                odo_factor = factor
                extra = {}
                if motion_k:
                    # Don't charge the odometer for an actor-only backtrack.
                    recovery = 1.10 if kl < .6 * target else 1.
                    odo_factor = min(1., max(.05, groups[2].get("k_lr_factor", 1.) * odo_scale * recovery))
                    extra = dict(**trials.info, ppo_guard_kl_after=kl,
                                 odo_lr_effective=groups[2]["lr"] * odo_scale,
                                 odo_lr_factor_next=odo_factor, ppo_odo_step_scale=odo_scale,
                                 ppo_joint_backtracks=max(0, attempt - 1))
                    if risk is not None:
                        factor_r = min(1., max(.05, risk.get("k_lr_factor", 1.) * risk_scale * recovery))
                        risk["k_lr_factor"] = factor_r
                        extra.update(risk_lr_effective=risk["lr"] * risk_scale,
                                     risk_lr_factor_next=factor_r, ppo_risk_step_scale=risk_scale)
                if guided:
                    extra.update(action_risk_greedy_kl_after=guided[0], ppo_guard_kl_after=kl)
                if audit is not None:
                    extra.update(ppo_rebuilt_kl_before=baseline, ppo_rebuilt_kl_proposed=first_rebuilt,
                                 ppo_rebuilt_kl_after=rebuilt, ppo_guard_kl_after=kl)
                groups[0]["k_lr_factor"] = factor
                groups[2]["k_lr_factor"] = odo_factor
                return dict(ppo_exact_kl_after=cached, ppo_kl_proposed=proposed, ppo_approx_kl=approx,
                            ppo_clip_fraction=clip, ppo_step_scale=scale, ppo_backtracks=attempt,
                            actor_lr_effective=groups[0]["lr"] * scale, k_lr_factor_next=factor, **extra)
            if attempt < retries:
                # Adam's displacement is linear in LR for a fixed gradient and state.
                if motion_k and attempt < len(controlled):
                    trials.probe(attempt, before, kl)
                    scale, odo_scale, risk_scale = trials.scales
                else:
                    # Nonlinear / interacting groups: shrink the entire current
                    # displacement and verify the resulting combined policy.
                    ratio = math.sqrt(.5 * target / kl)
                    # Crossing a discrete memory-selection boundary can keep
                    # KL nearly flat. Reserve the last two joint probes for
                    # progressively smaller steps, still checked end to end.
                    if motion_k and attempt > len(controlled):
                        ratio = min(ratio, .1 if attempt == retries - 1 else .25)
                    _shrink(policy, before, ratio)
                    odo_scale *= ratio
                    risk_scale *= ratio
                    scale *= ratio
        details = dict(ppo_rejected_kl=kl, ppo_rejected_cached_kl=cached,
                       ppo_kl_proposed=proposed, ppo_backtracks=retries)
        if audit is not None:
            details.update(ppo_rebuilt_kl_before=baseline, ppo_rebuilt_kl_proposed=first_rebuilt,
                           ppo_rejected_rebuilt_kl=rebuilt)
        if guided:
            details["ppo_rejected_guided_kl"] = max(guided)
        raise KLRejected(f"K policy KL {kl:g} still exceeds {target:g} after {retries} retries",
                         "post_update", **details)
    except BaseException:
        for p in params:
            p.copy_(before[p])
            if p in state:
                optimizer.state[p] = state[p]
            else:
                optimizer.state.pop(p, None)
        raise
