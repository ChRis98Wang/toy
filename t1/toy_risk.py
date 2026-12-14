"""Optional T1 experiment: over-limit toy contact within one control interval."""

import torch
from torch import nn


RISK_MODES = ("off", "shadow", "expected")


class ToyRisk(nn.Module):
    """Joint log odds from minimum forefoot, front-shank and other-body gaps.

    Only a single binary label is available per step. Do not interpret the
    three logsumexp terms as independently calibrated collision probabilities.
    """

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.full((3,), -2.0))
        self.raw_scale = nn.Parameter(torch.zeros(3))
        self.register_buffer("positives", torch.zeros((), dtype=torch.long))
        self.register_buffer("negatives", torch.zeros((), dtype=torch.long))

    def forward(self, gaps):
        # Positive slope magnitude: increasing any clearance cannot raise risk.
        scale = 0.5 + self.raw_scale.sigmoid()
        return torch.logsumexp(self.bias - scale * (gaps / 0.010), dim=-1)

    def mix(self):
        """Warm up expected returns. Counts are evidence of exposure, not calibration."""
        seen = torch.minimum(self.positives, self.negatives)
        return ((seen.float() - 16) / 48).clamp(0, 1)


def expected_reward(reward, info, hazard):
    """Blend a normal trot-clearance reward with the strict collision outcome."""
    # A collision zeroes all three bonuses, takes precedence over a goal,
    # and incurs a single failure cost even on a simultaneous fall or exit.
    removed = (
        info["survival_reward"] + info["progress_reward"] + info["clock_reward"]
        + 10.0 * info["goal"].float()
        + 8.0 * (~(info["fall"] | info["outside"])).float()
    )
    return reward - hazard * removed
