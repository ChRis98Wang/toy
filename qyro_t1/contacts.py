"""Latch the first over-limit robot-to-toy contact in a control interval."""

import math

import torch

DEFAULT_LIMIT_N = 0.5


class ToyContacts:
    def __init__(self, n, device, limit_n):
        if not math.isfinite(limit_n) or limit_n < 0:
            raise ValueError("The toy force limit must be finite and nonnegative")
        self.n, self.limit_n = n, limit_n
        self.peak = torch.zeros(n, device=device)
        self.first = torch.zeros(n, dtype=torch.long, device=device)
        self.body = torch.full_like(self.first, -1)
        self.first_force = torch.zeros_like(self.peak)

    def sample(self, substep, pairs, worlds, valid, force):
        # A single contact is a 3-D force, excluding torque. Do not sum against
        # other contacts or average a short impact over the five physics steps.
        a, b = pairs.unbind(-1)
        robot = torch.maximum(a, b)
        keep = valid & (torch.minimum(a, b) == -2) & (robot >= 0)
        index = worlds.long().clamp(0, self.n - 1) * 13 + robot.clamp_min(0)
        magnitudes = torch.where(keep, force.norm(dim=-1), 0.0)
        maximum = force.new_zeros(self.n * 13)
        maximum.scatter_reduce_(0, index, magnitudes, reduce="amax")
        peak, body = maximum.view(self.n, 13).max(dim=-1)
        crossed = (self.first == 0) & (peak > self.limit_n)
        self.first = torch.where(crossed, substep, self.first)
        self.first_force = torch.where(crossed, peak, self.first_force)
        self.body = torch.where(crossed, body, self.body)
        self.peak = torch.maximum(self.peak, peak)

    def terminate(self, reward, done, info):
        failed = self.first > 0
        # Contact has priority over goal. The same failure cost as falling is
        # applied once. A real done also stops the critic's return bootstrap.
        bonus = 10.0 * (failed & info["goal"]).float()
        penalty = 8.0 * (failed & ~(info["fall"] | info["outside"])).float()
        info.update(
            goal=info["goal"] & ~failed,
            toy_termination=failed,
            peak_toy_force_n=self.peak,
            first_toy_substep=self.first,
            first_toy_body=self.body,
            first_toy_force_n=self.first_force,
        )
        return reward - bonus - penalty, done | failed
