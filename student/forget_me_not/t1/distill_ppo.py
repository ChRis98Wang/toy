"""Optional on-policy objective for the Toy joint student.

The sampled action lives in normalized FMN coordinates, before the actuator
clamp. Teacher controls are demonstrations only, never policy samples.
"""
from dataclasses import dataclass
import math

import torch

from . import rl_critic
from .distill_protocol import SPATIAL_ACTOR


@dataclass(frozen=True)
class PPOConfig:
    weight: float = .01
    std: float = .03
    epochs: int = 3
    clip: float = .2
    gamma: float = .99
    lam: float = .95
    value_weight: float = .5
    max_grad_norm: float = 1.
    target_kl: float = .02

    def __post_init__(self):
        for name in ("weight", "value_weight", "target_kl"):
            x = getattr(self, name)
            if not math.isfinite(x) or x < 0:
                raise ValueError(f"PPO {name} must be finite and non-negative")
        if not isinstance(self.epochs, int) or self.epochs < 1:
            raise ValueError("PPO epochs must be a positive integer")
        if not (0 < self.std < math.inf and 0 < self.max_grad_norm < math.inf):
            raise ValueError("PPO std and max_grad_norm must be positive and finite")
        if not (0 < self.clip < 1 and 0 <= self.gamma <= 1 and 0 <= self.lam <= 1):
            raise ValueError("Expected PPO clip in (0,1), gamma and lam in [0,1]")


def value(model, proprio, command, privileged=None):
    """No gradients through actor inputs. Missing privileged state is a contract error."""
    net = getattr(model, "training_value", None)
    if net is not None:
        if privileged is None or privileged.shape != (*proprio.shape[:-1], rl_critic.WIDTH):
            raise ValueError("Missing or malformed pre-action privileged state")
        with torch.no_grad():
            x = torch.cat((proprio * model.scale, model.encode_command(command), privileged), -1)
        return net(x).squeeze(-1)
    if privileged is not None:
        raise ValueError("Unexpected privileged input to standard critic")
    blank = proprio.new_zeros(*proprio.shape[:-1], 84)
    return model.value(proprio, command, blank[..., :81], blank[..., 81:])


def _log_prob(mean, action, std):
    residual = (action - mean) / std
    return -.5 * residual.square().sum(-1) - mean.shape[-1] * (math.log(std) + .5 * math.log(2 * math.pi))


@torch.no_grad()
def sample_action(mean, std, generator=None):
    """Return the unsquashed draw and the matching joint log probability."""
    if not 0 < std < math.inf:
        raise ValueError("PPO std must be positive and finite")
    noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
    action = mean + std * noise
    return action, _log_prob(mean, action, std)


@torch.no_grad()
def gae(reward, values, bootstrap, done, mask, gamma, lam):
    """Only a valid, nonterminal last tick can bootstrap across a collection cut.

    Treat invalid or teacher-controlled intervals as gaps. Mask before doing
    arithmetic so even NaN labels in a gap cannot affect a preceding return.
    """
    values = torch.where(mask, values, 0.)
    following = torch.cat((values[1:], bootstrap[None]))
    keep = mask & ~done
    delta = torch.where(mask, reward, 0.) + gamma * torch.where(keep, following, 0.) - values
    adv = torch.empty_like(delta)
    carry = torch.zeros_like(bootstrap)
    for t in reversed(range(len(delta))):
        carry = delta[t] + (gamma * lam) * torch.where(keep[t], carry, 0.)
        adv[t] = carry
    return adv, adv + values


@torch.no_grad()
def prepare(model, batch, count, config, *, team=None):
    """Compute old values, returns and masked normalization once, before Adam."""
    shape = batch["valid"].shape
    net = getattr(model, "training_value", None)
    split = net is not None and net[-1].out_features == 3
    bootstrap_shape = (*shape[1:], 3) if split else shape[1:]
    for name, expected in (("action", (*shape, 12)), ("logp", shape), ("reward", shape),
                           ("bootstrap", bootstrap_shape)):
        if name not in batch or batch[name].shape != expected:
            raise ValueError(f"Expected PPO {name} with shape {tuple(expected)}")
    mask = policy_mask(batch)
    old = value(model, batch["proprio"], batch["command"], batch.get("privileged"))
    reward, done, keep = batch["reward"], batch["done"], mask
    weights = getattr(net, "adv_weights", rl_critic.EQUAL)
    if split or weights != rl_critic.EQUAL:
        if "critic_parts" not in batch or batch["critic_parts"].shape != (*shape, 2):
            raise ValueError("Split or weighted critic needs navigation and fall rewards")
        parts = rl_critic.split_reward(reward, batch["critic_parts"])
        if split:
            # Value targets stay in physical reward units for each head.
            reward = parts
            done, keep = done.unsqueeze(-1), mask.unsqueeze(-1)
        else:
            reward = rl_critic.combine(parts, weights)
    adv, returns = gae(reward, old, batch["bootstrap"], done, keep, config.gamma, config.lam)
    if split:
        # Linearity of GAE at common gamma/lambda. Never normalize or clip by head.
        adv = rl_critic.combine(adv, weights)
    if team is not None:
        adv = team.advantages(adv, mask, count)
    elif count > 1:
        centered = torch.where(mask, adv - adv.sum() / count, 0.)
        std = (centered.square().sum() / count).sqrt().clamp_min(1e-6)
        adv = centered / std
    return dict(ppo_mask=mask, ppo_adv=adv, ppo_returns=returns)


def policy_mask(batch):
    mask = batch["valid"] & ~batch["takeover"]
    if "ppo_lane" in batch or "explore_lane" in batch:
        if "ppo_lane" in batch and "explore_lane" in batch:
            raise ValueError("Ambiguous exploration mask")
        lanes = batch["ppo_lane"] if "ppo_lane" in batch else batch["explore_lane"]
        if lanes.dtype != torch.bool or lanes.shape != mask.shape:
            raise ValueError("Expected boolean PPO roles per tick and lane")
        mask &= lanes
    return mask


def loss_sums(model, mean, batch, config, point_logp=None):
    """Sum over this lane slice. The caller normalizes over all autonomous ticks."""
    mask = batch["ppo_mask"]
    action = torch.where(mask[..., None], batch["action"], 0.)
    new = _log_prob(torch.where(mask[..., None], mean, 0.), action, config.std)
    if getattr(model, "action_profile", None) == SPATIAL_ACTOR:
        if "ppo_lane" not in batch or point_logp is not None:
            raise ValueError("Spatial Actor PPO requires role masks and a joint-only likelihood")
    elif "ppo_lane" in batch:
        if point_logp is None or point_logp.shape != mask.shape:
            raise ValueError("Mix I requires the replayed categorical likelihood")
        new = new + point_logp
    log_ratio = torch.where(mask, new - batch["logp"], 0.)
    ratio = log_ratio.exp()
    adv = batch["ppo_adv"]
    policy = -torch.minimum(ratio * adv, ratio.clamp(1 - config.clip, 1 + config.clip) * adv).sum()
    v = value(model, batch["proprio"], batch["command"], batch.get("privileged"))
    split = v.ndim == mask.ndim + 1
    error = torch.where(mask[..., None] if split else mask, v - batch["ppo_returns"], 0.)
    critic = .5 * error.square().sum()
    with torch.no_grad():
        metrics = dict(ppo_policy_loss=policy.detach(), ppo_value_loss=critic.detach(),
                       ppo_approx_kl=(ratio - 1 - log_ratio).sum(),
                       ppo_clip_fraction=((ratio - 1).abs() > config.clip).float().sum(),
                       ppo_reward=torch.where(mask, batch["reward"], 0.).sum())
        net = getattr(model, "training_value", None)
        weights = getattr(net, "adv_weights", rl_critic.EQUAL)
        if net is not None:
            # Preserve the unweighted physical reward for longitudinal comparison.
            objective = batch["reward"] if weights == rl_critic.EQUAL else rl_critic.combine(
                rl_critic.split_reward(batch["reward"], batch["critic_parts"]), weights)
            metrics["ppo_weighted_reward"] = torch.where(mask, objective, 0.).sum()
        if split:
            for name, delta in zip(rl_critic.HEADS, error.unbind(-1)):
                metrics["ppo_value_" + name + "_loss"] = .5 * delta.square().sum()
            metrics["ppo_value_total_loss"] = .5 * rl_critic.combine(error, weights).square().sum()
        else:
            metrics["ppo_value_total_loss"] = critic.detach()
    return config.weight * policy + config.value_weight * critic, metrics
