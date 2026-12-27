"""Trust check for the joint-only K actor. No changes to collection or inference."""
import math

import torch

from .distill_ppo import _log_prob


@torch.no_grad()
def exact_sum(mean, issued, mask, std):
    """Sum over on-policy samples and joints for equal diagonal Gaussians."""
    if mean.shape != issued.shape or mean.shape[:-1] != mask.shape or mask.dtype != torch.bool:
        raise ValueError("K guard needs the issued mean and a matching PPO mask")
    delta = torch.where(mask[..., None], mean.float() - issued.float(), 0.)
    return delta.square().sum() * (.5 / std**2)


@torch.no_grad()
def measure(model, initial, data, chunks, n, ppo, replay):
    """Replay the actual observations, cache reads, history and reset boundaries."""
    totals = initial.new_zeros(3, dtype=torch.float32)
    for rows, frames, cuts in chunks:
        batch = {key: value[:, rows] for key, value in data.items()}
        mean = replay(model, initial[rows], batch, frames, cuts)
        mask = batch["ppo_mask"]
        exact = exact_sum(mean, batch["issued_mean"], mask, ppo.std)
        log_ratio = torch.where(mask, _log_prob(mean, batch["action"], ppo.std) - batch["logp"], 0.)
        delta = torch.expm1(log_ratio)
        totals.add_(torch.stack((exact, (delta - log_ratio).sum(), (delta.abs() > ppo.clip).sum())))
    return (totals / n).tolist()


@torch.no_grad()
def guarded_step(optimizer, check, target, *, retries=3):
    """Take a single Adam step. Backtrack its displacement, never its moment clock.

    train.make_optimizer orders groups as actor, critic, odometry, then any
    auxiliary heads. Only actor and odometry affect the replayed joint means.
    """
    groups = optimizer.param_groups
    controlled = (groups[0], groups[2])
    params = [p for group in groups for p in group["params"] if p.grad is not None]
    policy = [p for group in controlled for p in group["params"] if p.grad is not None]
    before = {p: p.detach().clone() for p in params}
    # Restore lazy state creation and steps too, even on failed replay.
    state = {p: {k: v.clone() if torch.is_tensor(v) else v for k, v in optimizer.state[p].items()}
             for p in params if p in optimizer.state}
    scale = 1.
    try:
        optimizer.step()
        for attempt in range(retries + 1):
            kl, approx, clip = check()
            if not all(map(math.isfinite, (kl, approx, clip))) or kl < 0.:
                raise FloatingPointError("Non-finite K policy replay after Adam")
            if not attempt:
                proposed = kl
            if kl <= target:
                # Aim below the limit, keeping headroom for the next rollout.
                factor = groups[0].get("k_lr_factor", 1.) * scale
                adjustment = min(1.10, math.sqrt(.6 * target / max(kl, 1.e-12)))
                factor = min(1., max(.01, factor * adjustment))
                for group in controlled:
                    group["k_lr_factor"] = factor
                return dict(ppo_exact_kl_after=kl, ppo_kl_proposed=proposed, ppo_approx_kl=approx,
                            ppo_clip_fraction=clip, ppo_step_scale=scale, ppo_backtracks=attempt,
                            actor_lr_effective=groups[0]["lr"] * scale, k_lr_factor_next=factor)
            if attempt < retries:
                # Adam's displacement is linear in LR for a fixed gradient and state.
                ratio = math.sqrt(.5 * target / kl)
                torch._foreach_lerp_(policy, [before[p] for p in policy], 1. - ratio)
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
