"""T1-V2 robot MJCF and differentiable forward kinematics."""

from functools import cache
import math
import os
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import torch

from .compile_utils import compile_cuda
from .joint_layout import WHEEL_INDICES


MJCF_PATH = Path(__file__).resolve().parents[1] / "assets" / "t1.xml"
LEGS = ("FL", "FR", "RL", "RR")
_LEG_PARTS = ("HIP_ROLL", "HIP_PITCH", "KNEE")
ACTUATOR_NAMES = tuple(f"{leg}_{part}" for leg in LEGS for part in _LEG_PARTS)
ACTUATED_JOINT_NAMES = tuple(f"{name}_Joint" for name in ACTUATOR_NAMES)
JOINT_NAMES = tuple(
    f"{leg}_{part}_Joint"
    for leg, parts in zip(LEGS, (_LEG_PARTS,) * 2 + ((_LEG_PARTS + ("FOOT",)),) * 2)
    for part in parts
)

ACTUATED_INDICES = tuple(i for i in range(len(JOINT_NAMES)) if i not in WHEEL_INDICES)
FOOT_BODIES = tuple(f"{leg}_FOOT_Link" for leg in LEGS)
FOOT_GEOMS = tuple(f"foot_{leg}" for leg in LEGS)
FOOT_SITES = tuple(f"sole_{leg}" for leg in LEGS)
RADII = (0.022, 0.022, 0.07, 0.07)
BODY_RADII = (0.03, 0.03, 0.02, 0.02, 0.03, 0.03, 0.027, 0.027, 0.08)

_XML = MJCF_PATH.read_text(encoding="utf-8")
_HOME_KEY = ET.fromstring(_XML).find("./keyframe/key[@name='home']")
QPOS0 = tuple(map(float, _HOME_KEY.attrib["qpos"].split()))
HOME = tuple(QPOS0[7 + i] for i in ACTUATED_INDICES)


@cache
@torch.inference_mode(False)
def _bounds(device, dtype):
    # Use the compiled model so inherited defaults and angle units are respected.
    m = mujoco.MjModel.from_xml_string(robot_xml())
    bounds = []
    for i, name in enumerate(ACTUATED_JOINT_NAMES):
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


def action_limits(like):
    """Return lower and upper limits [4,3] in FL, FR, RL, RR order, in radians."""
    return _bounds(like.device, like.dtype)


_HIP_OFFSETS = ((0.1734, 0.06, 0), (0.1734, -0.06, 0), (-0.1732, 0.057, 0), (-0.1732, -0.057, 0))
_KNEE_OFFSETS = ((0, 0.10615, -0.215), (0, -0.10615, -0.215), (0, 0.03365, -0.235), (0, -0.03395, -0.235))
_ANKLE_OFFSETS = (
    (-0.021555, 0, -0.21228),
    (-0.021555, 0, -0.21228),
    (0, 0.068415, -0.245),
    (0, -0.068415, -0.245),
)
_CENTER_OFFSETS = (
    (-0.021555, 0, -0.21228),
    (-0.021555, 0, -0.21228),
    (0, 0.043415, -0.245),
    (0, -0.043415, -0.245),
)
_SHIN_COLLIDERS = ((-0.006, 0, -0.13), (-0.006, 0, -0.13), (0, 0, -0.06), (0, 0, -0.06))
_THIGH_COLLIDERS = ((-0.005, 0.105, -0.195), (-0.005, -0.105, -0.195), (-0.008, 0.04, -0.1), (-0.008, -0.04, -0.1))
_CHASSIS_COLLIDER = (0, 0, 0.006)
# A four-entry block per leg includes ankles. Front feet have no ankle joints.
_JOINT_ROWS = (0, 1, 2, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15)


@cache
@torch.inference_mode(False)
def _geometry(device, dtype):
    """Read-only constants shared by collection and differentiable imagination.

    Cache by tensor device and dtype, never by a state tensor. Allocate ordinary
    tensors even when the first call is inside an inference-mode rollout.
    """
    def tensor(data):
        return torch.tensor(data, device=device, dtype=dtype)

    def indices(rows):
        return torch.tensor(rows, device=device, dtype=torch.long)

    angles = tensor((-math.pi / 2, -math.pi / 4, 0, math.pi / 4, math.pi / 2))
    radii = (RADII[0],) * 2 + (0.030,) * 4 + (0.040,) * 2 + (0.015,) * 10
    return SimpleNamespace(
        actuated=indices(ACTUATED_INDICES), rows=indices(_JOINT_ROWS),
        upper=tensor((_KNEE_OFFSETS, _THIGH_COLLIDERS)),
        lower=tensor((_CENTER_OFFSETS, _SHIN_COLLIDERS, _ANKLE_OFFSETS)),
        front_knees=indices((2, 5)), wheels=indices(WHEEL_INDICES),
        hip=tensor(_HIP_OFFSETS), knee=tensor(_KNEE_OFFSETS), ankle=tensor(_ANKLE_OFFSETS),
        center=tensor(_CENTER_OFFSETS), shin=tensor(_SHIN_COLLIDERS),
        thigh=tensor(_THIGH_COLLIDERS), chassis=tensor(_CHASSIS_COLLIDER),
        x=tensor((1, 0, 0)), y=tensor((0, 1, 0)), up=tensor((0, 0, 1)),
        down=tensor([(0, 0, r) for r in RADII]),
        rim_sin=angles.sin()[:, None], rim_cos=angles.cos()[:, None],
        inward=tensor([[-_ANKLE_OFFSETS[2][1] - 0.015], [-_ANKLE_OFFSETS[3][1] + 0.015]]),
        radii=tensor(radii), all_radii=tensor(radii + BODY_RADII[2:]),
    )


def robot_xml(wheel_kd: float = 0.5) -> str:
    """Return standalone robot MJCF with the given passive wheel damping."""
    if not math.isfinite(wheel_kd) or wheel_kd < 0:
        raise ValueError("wheel_kd must be finite and nonnegative")
    root = ET.fromstring(_XML)
    for index in WHEEL_INDICES:
        joint = root.find(f".//joint[@name='{JOINT_NAMES[index]}']")
        joint.set("damping", str(float(wheel_kd)))
    return ET.tostring(root, encoding="unicode")


def _rotate_pitch(angle: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    x, y, z = offset.unbind(-1)
    c, s = angle.cos(), angle.sin()
    return torch.stack((c * x + s * z, y.expand_as(angle), -s * x + c * z), dim=-1)


def _rotate_roll(angle: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    x, y, z = torch.broadcast_tensors(*offset.unbind(-1), angle)[:3]
    c, s = angle.cos(), angle.sin()
    return torch.stack((x, c * y - s * z, s * y + c * z), dim=-1)


def _leg_angles(q: torch.Tensor, geometry):
    angles = q[..., geometry.actuated].unflatten(-1, (4, 3))
    roll, pitch, knee = angles.unbind(-1)
    return roll, pitch, pitch + knee


def _to_world(local: torch.Tensor, p: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    return local @ R.transpose(-1, -2) + p[..., None, :]


def _sole_points(p, R, g, roll, shin, hips, knees):
    in_base = hips + _rotate_roll(roll, knees + _rotate_pitch(shin, g.center))
    centers = _to_world(in_base, p, R)
    return centers - g.down


def feet(p: torch.Tensor, R: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Return FL, FR, RL, RR sole points from base xyz, rotation, and 14 joint angles.

    Leading dimensions broadcast. The point is the site center minus its radius
    along world Z. Both wheel centers lie on their spin axes.
    """
    g = _geometry(q.device, q.dtype)
    roll, pitch, shin = _leg_angles(q, g)
    knees = _rotate_pitch(pitch, g.knee)
    return _sole_points(p, R, g, roll, shin, g.hip, knees)


def _pitch_group(angle, offsets):
    """Rotate several four-leg offset tables with one shared sine/cosine pair."""
    x, y, z = offsets.unbind(-1)
    c, s = angle.cos().unsqueeze(-2), angle.sin().unsqueeze(-2)
    rx = c * x + s * z
    return torch.stack((rx, y.expand_as(rx), -s * x + c * z), dim=-1).unbind(-3)


@compile_cuda
def _packed_kinematics(p, R, q, g):
    """Batched link rotations and one world translation for all 27 points."""
    roll, pitch, shin = _leg_angles(q, g)
    knees, thigh = _pitch_group(pitch, g.upper)
    sole, shank, ankle = _pitch_group(shin, g.lower)
    hips = g.hip.expand_as(knees)
    parts = torch.stack((knees + sole, knees + shank, thigh, knees,
                         knees + ankle, g.y.expand_as(knees)), -3)
    foot, shank, thigh, knee, ankle, pitch_axis = _rotate_roll(roll.unsqueeze(-2), parts).unbind(-3)
    origins = torch.stack((hips, hips, hips + knee, hips + ankle), dim=-2).flatten(-3, -2)
    axes = torch.stack((g.x.expand_as(hips), pitch_axis, pitch_axis, pitch_axis), dim=-2).flatten(-3, -2)
    chassis = g.chassis.expand(*q.shape[:-1], 1, 3)
    points = torch.cat((hips + foot, hips + shank, hips + thigh, chassis, origins[..., g.rows, :]), -2)
    soles, centers, joints = _to_world(points, p, R).split((4, 9, 14), dim=-2)
    world_axes = axes[..., g.rows, :] @ R.transpose(-1, -2)
    return soles - g.down, centers, joints, world_axes.expand_as(joints)


def kinematics(p: torch.Tensor, R: torch.Tensor, q: torch.Tensor):
    """Return soles, body collision centers, joint origins and joint axes in world space.

    Collision centers are four shins, four thighs, and the chassis. Each group
    uses FL, FR, RL, RR order. Joint origins and axes follow JOINT_NAMES.
    """
    g = _geometry(q.device, q.dtype)
    if q.is_cuda and q.dtype == torch.float32 and os.environ.get("TOY_FUSED_WM", "1") != "0":
        return _packed_kinematics(p, R, q, g)
    roll, pitch, shin = _leg_angles(q, g)
    knees = _rotate_pitch(pitch, g.knee)
    hips = g.hip.expand_as(knees)

    foot_points = _sole_points(p, R, g, roll, shin, hips, knees)
    shin_points = hips + _rotate_roll(roll, knees + _rotate_pitch(shin, g.shin))
    thigh_points = hips + _rotate_roll(roll, _rotate_pitch(pitch, g.thigh))
    chassis = g.chassis.expand(*q.shape[:-1], 1, 3)
    collision_points = _to_world(torch.cat((shin_points, thigh_points, chassis), dim=-2), p, R)

    knee_origins = hips + _rotate_roll(roll, knees)
    ankle_origins = hips + _rotate_roll(roll, knees + _rotate_pitch(shin, g.ankle))
    origins = torch.stack((hips, hips, knee_origins, ankle_origins), dim=-2).flatten(-3, -2)
    roll_axes = g.x.expand_as(hips)
    pitch_axes = _rotate_roll(roll, g.y)
    axes = torch.stack((roll_axes, pitch_axes, pitch_axes, pitch_axes), dim=-2).flatten(-3, -2)

    joint_origins = _to_world(origins[..., g.rows, :], p, R)
    joint_axes = axes[..., g.rows, :] @ R.transpose(-1, -2)
    return foot_points, collision_points, joint_origins, joint_axes.expand_as(joint_origins)


def toy_probes(p, R, q, *, whole_body=False):
    """Differentiable proximity probes, separate from solver contacts. Radii are read-only."""
    fp, cp, org, axes = kinematics(p, R, q)
    g = _geometry(fp.device, fp.dtype)
    up = g.up
    front = fp[..., :2, :] + RADII[0] * up
    # Sample the distal end as well as the middle of each foreleg cylinder.
    shank = cp[..., :2, :]
    distal = shank + 0.05 * torch.nn.functional.normalize(shank - org[..., g.front_knees, :], dim=-1)
    # Wheel width is much smaller than diameter. A single 70 mm sphere would
    # spuriously close narrow lateral gaps. Sample the lower arc in the wheel plane.
    axle = axes[..., g.wheels, :]
    along = torch.nn.functional.normalize(torch.linalg.cross(axle, up.expand_as(axle)), dim=-1)
    down = torch.linalg.cross(axle, along)
    arc = g.rim_sin * along.unsqueeze(-2) + g.rim_cos * down.unsqueeze(-2)
    centers = fp[..., 2:, :] + RADII[2] * up
    rim = centers.unsqueeze(-2) + (RADII[2] - 0.015) * arc
    # The second rear shin collider is inboard of the wheel joint origin.
    hub = org[..., g.wheels, :] + g.inward * axle
    probes = torch.cat((front, shank, distal, hub, rim.flatten(-3, -2)), dim=-2)
    if whole_body:
        # Forefeet, front shanks, then wheels and remaining collision groups.
        probes = torch.cat((probes, cp[..., 2:, :]), dim=-2)
    return fp, probes, g.all_radii if whole_body else g.radii
