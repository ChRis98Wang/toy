"""Time-correlated exploration for continuing-contact simulation rollouts only."""

import math

import torch

EXPLORATION_STD = 0.05
EXPLORATION_RHO = 0.85


def advance_exploration(noise, done):
    """Stationary AR(1) noise. Start each new episode with an independent draw."""
    fresh = EXPLORATION_STD * torch.randn_like(noise)
    continued = EXPLORATION_RHO * noise + math.sqrt(1 - EXPLORATION_RHO**2) * fresh
    return torch.where(done[..., None], fresh, continued)
