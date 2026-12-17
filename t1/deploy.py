"""Self-contained simulation inference graph for the direct T1 action contract."""

import math

import torch
from torch import Tensor, nn

from .eth.rotations import yaw_mat


def _sample(heights: Tensor, xy: Tensor, origin_xy: Tensor, resolution: float) -> Tensor:
    """TorchScript equivalent of HeightMap.query, including its edge convention."""
    u = ((xy[..., 0] - origin_xy[0]) / resolution).clamp(0., heights.size(0) - 1.001)
    v = ((xy[..., 1] - origin_xy[1]) / resolution).clamp(0., heights.size(1) - 1.001)
    i, j = u.floor().long(), v.floor().long()
    fu, fv = u - i, v - j
    a = heights[i, j] * (1 - fu) + heights[i + 1, j] * fu
    b = heights[i, j + 1] * (1 - fu) + heights[i + 1, j + 1] * fu
    return a * (1 - fv) + b * fv


class DeploymentPolicy(nn.Module):
    """Only actor, foothold predictor, normalizers and fixed scan/action constants."""

    def __init__(self, task, policy, fpm, *, fpm_active=True):
        super().__init__()
        # Static metadata for the caller supplying phase sin/cos at 50 Hz.
        self.gait_name = task.gait.name
        self.gait_hz = float(task.gait.hz)
        self.fpm_active = fpm_active
        self.register_buffer("bootstrap_xy", task.envelope.center.detach().clone())
        self.policy = policy
        # Avoid capturing FootholdPredictor.forward's Python module-level NUM_FEET.
        self.fpm = nn.Sequential(fpm.norm, fpm.net, nn.Unflatten(-1, (4, 2)))
        for name in ("patch", "action_home", "scale", "action_low", "action_high"):
            self.register_buffer(name, getattr(task, name).detach().clone())

    def forward(
        self, proprio: Tensor, feet_xy: Tensor, base_xyz: Tensor, rotation: Tensor,
        heights: Tensor, origin_xy: Tensor, resolution: float,
    ) -> tuple[Tensor, Tensor]:
        """Batched float32 inputs, one shared world height grid H[x,y] in metres.

        proprio is Task.proprio, including previous applied action, phase and 5D waypoint.
        Sole XY is ordered FL, FR, RL, RR. Rotation maps body coordinates to world.
        Return the action to feed back next tick and 12 joint targets in radians.
        """
        if proprio.dim() != 2 or proprio.size(1) != 56:
            raise ValueError("Expected proprio [N,56] with the 5D waypoint")
        n = proprio.size(0)
        if feet_xy.shape != (n, 4, 2) or base_xyz.shape != (n, 3) or rotation.shape != (n, 3, 3):
            raise ValueError("Expected feet_xy [N,4,2], base_xyz [N,3] and rotation [N,3,3]")
        if heights.dim() != 2 or heights.size(0) < 2 or heights.size(1) < 2 or origin_xy.shape != (2,):
            raise ValueError("Expected a shared height grid [Nx,Ny] of at least 2x2 and origin_xy [2]")
        if not math.isfinite(resolution) or resolution <= 0.:
            raise ValueError("Expected finite positive map resolution in metres")

        heading = yaw_mat(rotation)[..., :2, :2]
        to_world = heading.transpose(-1, -2)
        if self.fpm_active:
            centres = feet_xy + self.fpm(proprio) @ to_world
            predicted = (centres - base_xyz[:, None, :2]) @ heading
        else:
            predicted = self.bootstrap_xy.expand(n, -1, -1)
            centres = base_xyz[:, None, :2] + predicted @ to_world
        points = centres.unsqueeze(-2) + (self.patch @ to_world).unsqueeze(-3)
        z = _sample(heights, points, origin_xy, resolution)
        scan = (base_xyz[:, 2, None, None] - z - 0.4).clamp(-1., 1.)
        extra = torch.cat((scan.flatten(-2), predicted.flatten(-2)), dim=-1)
        action = self.policy(proprio, extra).clamp(self.action_low, self.action_high)
        return action, self.action_home + self.scale * action
