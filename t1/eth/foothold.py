"""ETH FPM and next-touchdown targets for four feet."""

from __future__ import annotations

import torch
from torch import nn

from .networks import NUM_FEET, RunningNorm
from .rotations import yaw_mat


def foot_predictor_mlp(input_size: int, output_size: int, hidden_dims: tuple[int, ...]) -> nn.Sequential:
    layers, last = [], input_size
    for h in hidden_dims:
        layers += [nn.Linear(last, h), nn.LayerNorm(h), nn.LeakyReLU(0.1)]
        last = h
    layers.append(nn.Linear(last, output_size))
    return nn.Sequential(*layers)


class FootholdPredictor(nn.Module):
    def __init__(self, in_dim: int, hidden: tuple[int, ...]):
        super().__init__()
        self.net = foot_predictor_mlp(in_dim, NUM_FEET * 2, hidden)
        self.norm = RunningNorm(in_dim)
        # Before the first supervised label, center perception under each current foot.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, state):
        return self.net(self.norm(state)).unflatten(-1, (NUM_FEET, 2))


@torch.no_grad()
def foothold_labels(feet, next_feet, R, contact, next_contact, done):
    """For each foot, find the next observed 0→1 contact within its current episode."""
    touchdown = (contact <= 0.5) & (next_contact > 0.5)
    target = torch.empty_like(feet[..., :2])
    valid = torch.empty_like(touchdown)
    latch = torch.zeros_like(next_feet[0, ..., :2])
    observed = torch.zeros_like(touchdown[0])
    for t in range(feet.shape[0] - 1, -1, -1):
        # A terminal transition can itself contain a touchdown. Its successor cannot supply one.
        observed = (observed & ~done[t].unsqueeze(-1)) | touchdown[t]
        latch = torch.where(touchdown[t].unsqueeze(-1), next_feet[t, ..., :2], latch)
        target[t] = latch - feet[t, ..., :2]
        valid[t] = observed
    heading = yaw_mat(R)[..., :2, :2]
    local = target @ heading
    return torch.where(valid.unsqueeze(-1), local, 0.0), valid
