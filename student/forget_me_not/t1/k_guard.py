"""Trust check for the joint-only K actor. No changes to collection or inference."""
import math

import torch

from .distill_ppo import _log_prob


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
def measure(model, initial, data, chunks, n, ppo, replay, *, guided=0):
    """Replay the actual observations, cache reads, history and reset boundaries."""
    totals = initial.new_zeros(4 if guided else 3, dtype=torch.float32)
    for rows, frames, cuts in chunks:
        batch = {key: value[:, rows] for key, value in data.items()}
        mean = replay(model, initial[rows], batch, frames, cuts)
        mask = batch["ppo_mask"]
        exact = exact_sum(mean, batch["issued_mean"], mask, ppo.std)
        log_ratio = torch.where(mask, _log_prob(mean, batch["action"], ppo.std) - batch["logp"], 0.)
        delta = torch.expm1(log_ratio)
        metrics = [exact, (delta - log_ratio).sum(), (delta.abs() > ppo.clip).sum()]
        if guided:
            greedy = batch["valid"] & ~batch["takeover"] & ~batch["ppo_lane"]
            metrics.append(exact_sum(mean, batch["issued_mean"], greedy, ppo.std) * (n / guided))
        totals.add_(torch.stack(metrics))
    return (totals / n).tolist()


def _shrink(params, before, ratio):
    if params:
        torch._foreach_lerp_(params, [before[p] for p in params], 1. - ratio)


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
        if not math.isfinite(baseline) or not 0. <= baseline <= min(1.e-4, .01 * target):
            raise RuntimeError(f"K-Motion rebuilt history mismatch before Adam (KL {baseline:g})")
    params = [p for group in groups for p in group["params"] if p.grad is not None]
    policy = [p for group in controlled for p in group["params"] if p.grad is not None]
    before = {p: p.detach().clone() for p in params}
    # Restore lazy state creation and steps too, even on failed replay.
    state = {p: {k: v.clone() if torch.is_tensor(v) else v for k, v in optimizer.state[p].items()}
             for p in params if p in optimizer.state}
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
            if kl <= target:
                # Aim below the limit, keeping headroom for the next rollout.
                factor = groups[0].get("k_lr_factor", 1.) * scale
                adjustment = min(1.30 if motion_k else 1.10, math.sqrt(.6 * target / max(kl, 1.e-12)))
                # Floors apply only to the *next proposal*. Never clamp a
                # displacement before its acceptance or skip the KL check.
                factor = min(1., max(.05 if motion_k else .01, factor * adjustment))
                odo_factor = factor
                extra = {}
                if motion_k:
                    # Don't charge the odometer for an actor-only backtrack.
                    recovery = 1.10 if kl < .6 * target else 1.
                    odo_factor = min(1., max(.05, groups[2].get("k_lr_factor", 1.) * odo_scale * recovery))
                    extra = dict(odo_lr_effective=groups[2]["lr"] * odo_scale,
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
                if motion_k and attempt == 1:
                    # Restore the original joint search direction at the
                    # first trial's scale without cutting the actor twice.
                    _shrink([p for p in groups[2]["params"] if p.grad is not None], before, scale)
                    odo_scale = scale
                elif motion_k and attempt == 2 and risk is not None:
                    _shrink([p for p in risk["params"] if p.grad is not None], before, scale)
                    risk_scale = scale
                else:
                    ratio = math.sqrt(.5 * target / kl)
                    if motion_k and not attempt:
                        _shrink([p for p in groups[0]["params"] if p.grad is not None], before, ratio)
                    else:
                        _shrink(policy, before, ratio)
                        odo_scale *= ratio
                        risk_scale *= ratio
                    scale *= ratio
        raise RuntimeError(f"K policy KL {kl:g} still exceeds {target:g} after {retries} retries")
    except BaseException:
        for p in params:
            p.copy_(before[p])
            if p in state:
                optimizer.state[p] = state[p]
            else:
                optimizer.state.pop(p, None)
        raise
