"""One-step contact probability for continuing T1 runs, independent of termination."""

import torch
from torch import nn


def hit_cost(hit, scale):
    """Charge once per 20 ms interval, even on sustained contact with one toy."""
    return 1.2 * scale * hit


class ContactRisk(nn.Module):
    """One monotone logit. Train separate instances for contact and severity given contact."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.full((3,), -2.0))
        self.raw_scale = nn.Parameter(torch.zeros(3))
        self.register_buffer("positives", torch.zeros((), dtype=torch.long))
        self.register_buffer("negatives", torch.zeros((), dtype=torch.long))

    def forward(self, gaps):
        # Increasing clearance in any group must never raise the hit probability.
        slope = 0.5 + self.raw_scale.sigmoid()
        return torch.logsumexp(self.bias - slope * (gaps / 0.010), dim=-1)

    def mix(self):
        """Only trust a learned penalty after observing both classes."""
        seen = torch.minimum(self.positives, self.negatives)
        return ((seen.float() - 16) / 48).clamp(0, 1)
