"""Static terrain clearance for the Teacher V2 rear-wheel swing, in metres."""

from functools import cache

import torch

from .compile_utils import compile_cuda
from .eth.rotations import yaw_mat
from .foothold_safety import (
    HUB_HALF_WIDTH, HUB_OFFSET, HUB_RADIUS, PAD, TIRE_HALF_WIDTH, TIRE_RADIUS,
)


@cache
def _stencil(device, dtype, precision):
    """Reusable geometry only. The height field always comes from the live layout."""
    def cylinder(radius, half_width, inward, count):
        x = torch.linspace(-radius - PAD, radius + PAD, count, device=device, dtype=dtype)
        y = torch.linspace(-half_width - PAD, half_width + PAD, 5, device=device, dtype=dtype)
        x, y = torch.meshgrid(x, y + inward, indexing="ij")
        # Height above the wheel sole of the cylinder's padded lower surface.
        z = TIRE_RADIUS - ((radius + PAD)**2 - x.square()).clamp_min(0.).sqrt()
        return torch.stack((x, y, z), -1).flatten(0, 1)

    probes = torch.cat((cylinder(TIRE_RADIUS, TIRE_HALF_WIDTH, 0., 11),
                        cylinder(HUB_RADIUS, HUB_HALF_WIDTH, HUB_OFFSET, 7)))
    # Endpoints have no lift authority. The landing checker handles touchdown.
    t = torch.arange(1, 16, device=device, dtype=dtype) / 16
    # Match world_reference.compose: both rear legs have zero reach bias.
    blend = t.pow(3) * (10. - 15. * t + 6. * t.square()) if precision else t.square() * (3. - 2. * t)
    bump = (4. * t * (1. - t)).square()
    return probes, blend, bump, bump * (1.75 - .75 * bump)


@compile_cuda
def _required_height(hm, path, offsets, underside):
    # Fuse the gather and reduction on CUDA. Ignore actual floor samples,
    # including under the padded tyre. Low toys may fit below the housing.
    samples = hm.query_nearest(path[..., None, :] + offsets[..., None, :, :])
    return torch.where(samples > 0., samples - underside, 0.).amax(-1).relu()


@torch.no_grad()
def wheel_swing_lift(task, start_xyz, goal_xy, R, baseline):
    """Augment only RL/RR lift. Model horizontal axles at lift-off yaw.

    A sample estimates the extra amplitude needed *at that phase* to clear
    the obstacle. Preserve a terrain-height reserve like LandingClearance
    for tracking lag. This is a bounded reference, not a feasibility proof.
    """
    g = task.gait
    probes, blend, bump, gain = _stencil(R.device, R.dtype, hasattr(g, "swing"))
    heading = yaw_mat(R)[..., :2, :2]
    forward, left = heading.unbind(-1)
    inward = torch.stack((-left, left), -2)
    offsets = (forward[..., None, None, :] * probes[:, 0:1]
               + inward[..., None, :] * probes[:, 1:2])
    start = start_xyz[..., 2:, :]
    path = torch.lerp(start[..., None, :2], goal_xy[..., 2:, None, :], blend[:, None])
    needed = _required_height(task.hm, path, offsets, probes[:, 2])
    nominal = start[..., 2:3] * (1. - blend) + g.lift * bump
    deficit = torch.where(needed > 0., (needed - nominal) / gain, 0.)
    lift = torch.maximum(needed, deficit).amax(-1).clamp_max(g.extra_lift)
    rear = torch.maximum(baseline[..., 2:], lift)
    return torch.cat((baseline[..., :2], rear), -1)
