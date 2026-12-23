"""One-step contact probability for continuing T1 runs, independent of termination."""

import torch
from torch import nn


def hit_cost(hit, scale):
    """Charge once per 20 ms interval, even on sustained contact with one toy."""
    return 1.2 * scale * hit


class _CalibratedRisk(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("positives", torch.zeros((), dtype=torch.long))
        self.register_buffer("negatives", torch.zeros((), dtype=torch.long))

    def mix(self):
        """Only trust a learned penalty after observing both classes."""
        seen = torch.minimum(self.positives, self.negatives)
        return ((seen.float() - 16) / 48).clamp(0, 1)


class ContactRisk(_CalibratedRisk):
    """One monotone logit. Train separate instances for contact and severity given contact."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.full((3,), -2.0))
        self.raw_scale = nn.Parameter(torch.zeros(3))

    def forward(self, gaps):
        # Increasing clearance in any group must never raise the hit probability.
        slope = 0.5 + self.raw_scale.sigmoid()
        return torch.logsumexp(self.bias - slope * (gaps / 0.010), dim=-1)


class ClosingRisk(_CalibratedRisk):
    """Logit of peak >60 N given contact. Share coefficients across symmetric probes."""

    def __init__(self):
        super().__init__()
        # robot.toy_probes: feet, fore shanks, hubs, rims, rear shanks, upper body.
        groups = [0]*2 + [1]*4 + [2]*2 + [3]*10 + [2]*2 + [4]*5
        self.register_buffer("group", torch.tensor(groups), persistent=False)
        self.bias = nn.Parameter(torch.full((5,), -1.))
        self.raw_scale = nn.Parameter(torch.zeros(5))
        self.raw_speed = nn.Parameter(torch.zeros(5))
        self.raw_domain = nn.Parameter(torch.zeros(3))

    def condition(self, physics):
        # Fixed over each imagined trajectory. See physics_context.pack_context.
        domain = torch.stack((physics[..., :12].mean(-1) / 80. - 1.,
                              physics[..., -5], physics[..., -2]), -1)
        offset = (domain * self.raw_domain.tanh()).sum(-1)
        bias = self.bias.index_select(0, self.group)
        slope = (.5 + self.raw_scale.sigmoid()).index_select(0, self.group)
        speed = (2. * self.raw_speed.sigmoid()).index_select(0, self.group)
        return bias, slope, speed, offset

    def forward(self, gaps, closing, condition):
        # Evaluate paired features before reduction. Duplicating a wheel rim
        # probe cannot raise the score. Bound the influence of fast, remote limbs.
        bias, slope, speed, offset = condition
        score = bias - slope * (gaps / .010) + speed * torch.log1p(closing.clamp(0., 3.))
        return score.amax(-1) + offset
