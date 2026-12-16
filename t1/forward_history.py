"""Causal, reward-only displacement history for the continuing course."""

import torch

from .sim import DT


WINDOW = 15  # 300 ms at 50 Hz, approximately one support transfer in both gaits


def empty_history(like):
    """One row per lane: 14 preceding displacements, then their valid count."""
    return like.new_zeros(*like.shape, WINDOW)


def advance_history(history, dx):
    """Include the current transition. Return a fresh history so resets cannot
    modify stored rollout rows and imagined displacements keep their gradients.
    """
    count = history[..., -1] + 1
    net_vx = (history[..., :-1].sum(-1) + dx) / (DT * count)
    updated = torch.cat((
        history[..., 1:-1], dx.unsqueeze(-1), count.clamp_max(WINDOW - 1).unsqueeze(-1),
    ), dim=-1)
    return net_vx, updated
