"""Mix I on-policy replay guard for the continuous and categorical draws."""
import math

import torch

from .distill_ppo import log_ratio_of_action


@torch.no_grad()
def measure(model, initial, data, chunks, n, ppo, replay):
    """Sample KL conditioned on rollout history. Use the same mask and lift draws as PPO."""
    totals = initial.new_zeros(2, dtype=torch.float32)
    for rows, frames, cuts in chunks:
        batch = {key: value[:, rows] for key, value in data.items()}
        out = replay(model, initial[rows], batch, frames, cuts)
        ratio = log_ratio_of_action(out["mean"], batch, ppo, out.get("point_logp"))
        delta = torch.expm1(ratio)
        totals.add_(torch.stack(((delta - ratio).sum(), (delta.abs() > ppo.clip).sum())))
    return (totals / n).tolist()


@torch.no_grad()
def guarded_step(optimizer, check, target, *, retries=3):
    """Take a single Adam step. Backtrack its displacement, never its moment clock.

    train.make_optimizer orders groups as actor, critic, odometry, then any
    auxiliary heads. E shares the auxiliary foothold predictor with its
    action decoder and adds a mapper group. Include both in backtracking.
    """
    groups = optimizer.param_groups
    controlled = [groups[0], *groups[2:]]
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
            kl, clip = check()
            if not all(map(math.isfinite, (kl, clip))) or kl < 0.:
                raise FloatingPointError("Non-finite Joint policy replay after Adam")
            if not attempt:
                proposed = kl
            if kl <= target:
                # Aim below the limit, keeping headroom for the next rollout.
                factor = groups[0].get("joint_lr_factor", 1.) * scale
                adjustment = min(1.10, math.sqrt(.6 * target / max(kl, 1.e-12)))
                factor = min(1., max(.01, factor * adjustment))
                for group in controlled:
                    group["joint_lr_factor"] = factor
                return dict(ppo_approx_kl_after=kl, ppo_kl_proposed=proposed, ppo_approx_kl=kl,
                            ppo_clip_fraction=clip, ppo_step_scale=scale, ppo_backtracks=attempt,
                            actor_lr_effective=groups[0]["lr"] * scale, joint_lr_factor_next=factor)
            if attempt < retries:
                # Adam's displacement is linear in LR for a fixed gradient and state.
                ratio = math.sqrt(.5 * target / kl)
                torch._foreach_lerp_(policy, [before[p] for p in policy], 1. - ratio)
                scale *= ratio
        raise RuntimeError(f"Joint policy KL {kl:g} still exceeds {target:g} after {retries} retries")
    except BaseException:
        for p in params:
            p.copy_(before[p])
            if p in state:
                optimizer.state[p] = state[p]
            else:
                optimizer.state.pop(p, None)
        raise
