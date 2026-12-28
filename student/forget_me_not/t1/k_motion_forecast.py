"""K-Motion's causal, shared per-leg refinement and quiet-window ranking."""
import torch
from torch import nn
from torch.nn import functional as F

from .lead_warning import first_hard

RANK_WEIGHT = .002


class LegForecast(nn.Module):
    """Refine the 120 ms reference and the six nested time-split logits.

    The four legs share one decoder. Only the current measured state, previous
    command, gait clock, geometry estimates and existing global hidden are read.
    This module neither issues commands nor consumes future collision labels.
    """
    def __init__(self):
        super().__init__()
        self.global_features = nn.Linear(96, 64, bias=False)
        self.local = nn.Linear(48, 64)
        self.out = nn.Sequential(nn.LayerNorm(64), nn.ELU(), nn.Linear(64, 8))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        self.register_buffer("identity", torch.tensor([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]]),
                             persistent=False)  # front/back, left/right

    def forward(self, hidden, sensors, spatial, field):
        # Channels 6:42 are q, qdot and last issued q, each in FL/FR/RL/RR order.
        joints = sensors[..., 6:42].unflatten(-1, (3, 4, 3)).transpose(-3, -2).flatten(-2)
        shape = (*joints.shape[:-1], 2)
        phase = sensors[..., 42:44].unsqueeze(-2).expand(shape)
        evidence = spatial.detach().unflatten(-1, (2, 4, 16)).transpose(-3, -2).flatten(-2)
        terrain = field.detach().unflatten(-1, (4, 3))
        features = torch.cat((joints, phase, self.identity.expand(shape), evidence, terrain), -1)
        delta = self.out(self.local(features) + self.global_features(hidden).unsqueeze(-2))
        return delta[..., :2], delta[..., 2:]


def _episode_index(values, done):
    """Group [tick, lane, leg] by episode without crossing a reset.

    The terminal transition belongs to the episode it closes. A lane has
    at most T episodes, so the scratch buffer is linear in rollout size.
    """
    if done.shape != values.shape[:2] or done.dtype != torch.bool:
        raise ValueError("Expected boolean terminal flags [tick, lane]")
    ends = done.long()
    return (ends.cumsum(0) - ends).unsqueeze(-1).expand_as(values)


def _episode_sum(values, episode):
    totals = torch.zeros_like(values).scatter_add_(0, episode, values)
    return totals.gather(0, episode)


@torch.no_grad()
def rank_weights(targets, clean, samples, done):
    """Normalize over the rollout before replay is split by environment.

    Every label already excludes resets, missing tails and teacher/PPO lanes.
    Require both outcome classes for the same leg, lane and episode.
    """
    positive = targets[:, :, 2, :, 1] & ~targets[:, :, 1, :, 1]
    eligible = clean > 0
    has_negative = _episode_sum((eligible & ~positive).float(), _episode_index(eligible, done)) > 0
    pairs = eligible & positive & has_negative
    # Avoid a single rare hit carrying the entire auxiliary objective.
    return pairs.float() * (samples / pairs.sum().clamp_min(32))


def rank_sum(prob, targets, clean, weights, done):
    """Compare a positive to the log-mean-exp of same-episode negative logits.

    With max mining, one ambiguous frame could suppress a cue useful at
    most impacts. Each negative now receives gradient proportional to its
    odds. Averaging avoids rewarding shorter episodes. Work and storage
    stay linear in ticks, with no all-pairs matrix.
    """
    positive = targets[:, :, 2, :, 1] & ~targets[:, :, 1, :, 1]
    eligible = clean > 0
    mass = torch.where(eligible, first_hard(prob.float()), .5)
    p = mass.clamp(1.e-7, 1. - 1.e-7)
    odds = p / (1. - p)
    neg = eligible & ~positive
    episode = _episode_index(neg, done)
    count = _episode_sum(neg.float(), episode)
    negative_odds = _episode_sum(torch.where(neg, odds, 0.), episode)
    # softplus(log(mean_negative_odds) - log(positive_odds)).
    # log1p also handles episodes with zero negatives without log(0).
    return (weights * torch.log1p(negative_odds / count.clamp_min(1.) / odds)).sum()
