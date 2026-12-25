"""Sensor-only footprint costs in the heading frame, shared by play and training."""
import torch
from torch import nn
from torch.nn import functional as F

from .risk_field import dilate_foot_wheel, xy_to_norm


class SweptRisk(nn.Module):
    """Evaluate four banks of 49 points with two batched grid queries."""

    def __init__(self, *, restore=False):
        super().__init__()
        # The checkpoint carries fixed link offsets. Inference needs no simulator.
        offsets = torch.zeros(3, 2, 3)
        if not restore:
            from t1.robot import _geometry
            g = _geometry(torch.device("cpu"), torch.float32)
            offsets = torch.stack((g.hip[2:], g.knee[2:], g.center[2:]))
        self.register_buffer("offsets", offsets)
        self.register_buffer("fraction", torch.linspace(0., 1., 21).view(1, 1, 1, -1, 1),
                             persistent=False)

    def hubs(self, q, gravity):
        """Rear wheel hubs from measured joint angles, aligned with the ToF grid."""
        hip, knee, center = self.offsets.unbind()
        roll, pitch, bend = q[:, 6:].reshape(-1, 2, 3).unbind(-1)

        def rotate(angle, link):
            x, y, z = link.unbind(-1)
            c, s = angle.cos(), angle.sin()
            return torch.stack((c*x + s*z, y.expand_as(c), c*z - s*x), -1)

        x, y, z = (rotate(pitch, knee) + rotate(pitch + bend, center)).unbind(-1)
        c, s = roll.cos(), roll.sin()
        hubs = hip + torch.stack((x, c*y - s*z, s*y + c*z), -1)
        up = F.normalize(-gravity, dim=-1)
        left = F.normalize(torch.stack((torch.zeros_like(up[:, 0]), up[:, 2], -up[:, 1]), -1), dim=-1)
        axes = torch.stack((torch.linalg.cross(left, up), left), -1)
        return hubs @ axes

    @torch.no_grad()
    def forward(self, prob, observed, targets, start):
        """Project the whole hub-to-target XY segment, not a 3D dynamics rollout.

        Peak and path mean retain a ranking signal even when all paths share
        an initial hazard. Unknown space has a neutral prior. Sensor vetoes
        remain authoritative in CandidateRisk.locked. Quantize before use so
        the online and replay costs agree exactly at 1 byte per candidate.
        """
        field = torch.where(observed, prob.float(), .5)
        front, rear = dilate_foot_wheel(field)

        def sample(grid, xy):
            # A zero outside the grid after centering corresponds to p=0.5.
            return .5 + F.grid_sample(grid[:, None] - .5, xy_to_norm(xy),
                                       align_corners=False).squeeze(1)

        feet = sample(front, targets[:, :2])
        path = torch.lerp(start[:, :, None, None], targets[:, 2:, :, None], self.fraction)
        risk = sample(rear, path.flatten(1, 2)).unflatten(1, (2, -1))
        wheels = .65 * risk.amax(-1) + .35 * risk.mean(-1)
        return torch.cat((feet, wheels), 1).clamp(0., 1.).mul_(255.).round_().byte()
