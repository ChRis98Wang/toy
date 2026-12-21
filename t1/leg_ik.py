"""Batched 3-D inverse kinematics for T1's normal, knee-flexed gait branch."""

from functools import cache

import mujoco
import torch

from . import robot
from .compile_utils import compile_cuda


@cache
@torch.inference_mode(False)
def _bounds(device, dtype):
    # Use the compiled model so inherited defaults and angle units are respected.
    m = mujoco.MjModel.from_xml_string(robot.robot_xml())
    bounds = []
    for i, name in enumerate(robot.ACTUATED_JOINT_NAMES):
        j = m.joint(name).id
        if m.actuator_trnid[i, 0] != j:
            raise ValueError(f"Unexpected T1 actuator order at {name}")
        lo, hi = -float("inf"), float("inf")
        if m.jnt_limited[j]:
            lo, hi = m.jnt_range[j]
        if m.actuator_ctrllimited[i]:
            a, b = m.actuator_ctrlrange[i]
            lo, hi = max(lo, a), min(hi, b)
        if lo >= hi:
            raise ValueError(f"No joint/control range intersection for {name}")
        bounds.append((lo, hi))
    return torch.tensor(bounds, device=device, dtype=dtype).view(4, 3, 2).unbind(-1)


def limits(like):
    """Return lower and upper limits [4,3] in FL, FR, RL, RR order, in radians."""
    return _bounds(like.device, like.dtype)


@cache
@torch.inference_mode(False)
def _geometry(device, dtype):
    # Cache constants on the correct device even when first called during inference.
    hips, knees, centers, down = (
        torch.tensor(data, device=device, dtype=dtype)
        for data in (robot._HIP_OFFSETS, robot._KNEE_OFFSETS, robot._CENTER_OFFSETS,
                     [(0., 0., radius) for radius in robot.RADII])
    )
    lateral = knees[:, 1] + centers[:, 1]
    a = -knees[:, 2]
    b = torch.hypot(centers[:, 0], centers[:, 2])
    bias = torch.atan2(-centers[:, 0], -centers[:, 2])
    return hips, knees, centers, down, lateral, a, b, bias


def solve(p, R, feet_world):
    """Solve world sole targets using the same convention as robot.feet.

    p[...,3], R[...,3,3] and feet_world[...,4,3] broadcast over leading axes.
    Return joint angles [...,4,3], validity and FK error in metres [...,4].
    Reject singular, out-of-range and missing targets per leg. Callers must
    gate on validity before using the bounded result as a command.
    """
    geometry = _geometry(p.device, p.dtype)
    hips, _, _, down, *_ = geometry
    # A blocked planner target can be NaN. Mask before matmul so that even
    # masked-out targets cannot contaminate the gradient w.r.t. orientation.
    finite = torch.isfinite(feet_world).all(-1)
    soles = torch.where(finite[..., None], feet_world, 0.)
    xyz = (soles + down - p[..., None, :]) @ R - hips
    return _solve_local(xyz, finite, geometry, limits(p))


def _joint_solution(xyz, finite, geometry, bounds):
    *_, lateral, a, b, bias = geometry
    lo, hi = bounds
    x, y, z = xyz.unbind(-1)

    # In the sagittal plane prior to roll, the centre is (x, lateral, -depth).
    # Solve the signed angular difference from the cross and dot products.
    depth_sq = y.square() + z.square() - lateral.square()
    depth = depth_sq.clamp_min(1e-8).sqrt()
    roll = torch.atan2(depth * y + lateral * z,
                       torch.where(depth_sq > 1e-8, lateral * y - depth * z, 1.))
    cosine = (x.square() + depth.square() - a.square() - b.square()) / (2 * a * b)
    # The knee and the roll singularities need finite derivatives even on
    # rejected rows, since an imagined rollout backpropagates through all rows.
    bent = -torch.acos(cosine.clamp(-1 + 1e-6, 1 - 1e-6))
    pitch = torch.atan2(-x, depth) - torch.atan2(b * bent.sin(), a + b * bent.cos())
    raw = torch.stack((roll, pitch, bent - bias), -1)
    q = raw.clamp(lo, hi)
    valid = (finite & (depth_sq > 1e-8) & (cosine.abs() < 1 - 1e-6)
             & ((q - raw).abs() <= 1e-6).all(-1))
    return q, valid


def _solve_local(xyz, finite, geometry, bounds):
    _, knees, centers, *_ = geometry
    q, valid = _joint_solution(xyz, finite, geometry, bounds)

    # Verify the clipped solution using the actual T1 offsets, including
    # the front shank's x bias and the different rear wheel centre offsets.
    roll, pitch, knee = q.unbind(-1)
    fk = robot._rotate_roll(roll, robot._rotate_pitch(pitch, knees)
                            + robot._rotate_pitch(pitch + knee, centers))
    error = (fk - xyz).norm(dim=-1)
    return q, valid & (error <= 1e-4), error


@compile_cuda
def _ground_tile(xy, p, R, geometry, bounds):
    hips, _, _, down, *_ = geometry
    # Ground soles have z=0. Keep solve's 4x3 matmul for rounding near limits.
    # Non-finite rows cannot affect another leg and this path has no gradient.
    rel_xy = xy - p[..., None, None, :2]
    rel_z = down[:, 2] - p[..., 2, None]
    rel = torch.cat((rel_xy, rel_z[..., None, :, None].expand_as(rel_xy[..., :1])), -1)
    xyz = rel @ R.unsqueeze(-3) - hips
    del rel, rel_xy, rel_z
    return _solve_local(xyz, torch.isfinite(xy).all(-1), geometry, bounds)[1]


# At FP32 this is 4 MiB of input, or roughly 33 MiB of eager IK scratch.
_MAX_TILE_VALUES = 1 << 20


@torch.no_grad()
def ground_reachable(xy, p, R):
    """Validity for [..., candidates, legs, 2] without retaining a grid of solutions."""
    geometry, bounds = _geometry(p.device, p.dtype), limits(p)
    # The grid is independent along its candidate axis. Tile by shape only, so
    # the same kernel sequence replays even when the leg validity flags change.
    if xy.numel() <= _MAX_TILE_VALUES:
        return _ground_tile(xy, p, R, geometry, bounds)
    count = (xy.numel() + _MAX_TILE_VALUES - 1) // _MAX_TILE_VALUES
    return torch.cat([_ground_tile(part, p, R, geometry, bounds)
                      for part in xy.chunk(count, dim=-3)], dim=-2)
