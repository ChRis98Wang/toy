"""ETH FPM and next-touchdown targets for four feet."""

from __future__ import annotations

import torch
from torch import nn

from ..precision_mode import MLPLinear
from .networks import NUM_FEET, RunningNorm
from .rotations import yaw_mat


def foot_predictor_mlp(input_size: int, output_size: int, hidden_dims: tuple[int, ...]) -> nn.Sequential:
    layers, last = [], input_size
    for h in hidden_dims:
        layers += [MLPLinear(last, h), nn.LayerNorm(h), nn.LeakyReLU(0.1)]
        last = h
    layers.append(MLPLinear(last, output_size))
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
    # One reverse prefix scan for touch and one for reset. A touchdown on
    # the terminal frame is valid, but no label can cross the next reset.
    n = touchdown.shape[0]
    rows = torch.arange(n, device=feet.device).view((n,) + (1,) * (touchdown.ndim - 1))

    def first(mask):
        return torch.where(mask, rows, n).flip(0).cummin(0).values.flip(0)

    hit = first(touchdown)
    valid = (hit < n) & (hit <= first(done.unsqueeze(-1)))
    index = hit.clamp_max(n - 1).unsqueeze(-1).expand_as(feet[..., :2])
    target = next_feet[..., :2].gather(0, index) - feet[..., :2]
    heading = yaw_mat(R)[..., :2, :2]
    local = target @ heading
    return torch.where(valid.unsqueeze(-1), local, 0.0), valid
