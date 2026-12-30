"""Deployable T1 joint prior from the measured IMU, clock and local waypoint."""
from functools import cache
import math

import torch

from . import gait, waypoint
from .rl_clock import LEAN_BAND, QUIET_GAINS as _QUIET_GAINS, RECOVERY_GAINS as _RECOVERY_GAINS, RESIDUAL_SCALE


_RATE_LOOKAHEAD_S = .10
_QUIET_LEAN, _RECOVERY_LEAN = LEAN_BAND
_MAX_DEPTH_CORRECTION_M = .040
_MAX_TURN = .40
_MAX_SIDE_STEP_M = .090
_COMMAND_RATE_RAD = .20
_PD_GUARD_NM = 30.


@cache
@torch.inference_mode(False)
def _geometry(device):
    # Load the algebra and geometry only while the assist is live.
    from t1 import leg_ik
    from t1.gait import Trot
    from .rl_clock import SLOW, STRIDE

    settings = {name: SLOW[name] for name in ("frequency", "duty", "speed", "lift")}
    curve = Trot(device, **settings)
    curve.stride = STRIDE
    model = leg_ik._geometry(device, curve.x.dtype)
    hips, _, _, _, lateral, thigh, shank, _ = model
    footprint_x = hips[:, 0] + curve.x
    footprint_y = hips[:, 1] + lateral
    # Leave the knee at least .32 rad of flexion.
    reach_sq = thigh.square() + shank.square() + 2. * thigh * shank * math.cos(.32)
    return curve, model, footprint_x, footprint_y, reach_sq


def _recovery_weight(lean):
    weight = ((lean.norm(dim=-1) - _QUIET_LEAN) / (_RECOVERY_LEAN - _QUIET_LEAN)).clamp(0., 1.)
    return weight.square() * (3. - 2. * weight)


def _reachable_targets(x, y, depth, lean, footprint, reach, gains):
    # A deeper target on the leaning side produces a restoring contact moment.
    lean_x, lean_y = lean.clamp(-.35, .35).unbind(-1)
    footprint_x, footprint_y = footprint
    roll_gain, pitch_gain, placement = gains
    correction = (pitch_gain * lean_x[..., None] * footprint_x
                  + roll_gain * lean_y[..., None] * footprint_y)
    depth = depth + correction.clamp(-_MAX_DEPTH_CORRECTION_M, _MAX_DEPTH_CORRECTION_M)
    x = x + placement * lean_x[..., None]
    y = y + placement * lean_y[..., None]
    # Crop horizontal reach before reducing stance depth. The roll axis is
    # laterally offset, so the available sagittal reach depends on y.
    lateral, reach_sq = reach
    usable_sq = reach_sq + lateral.square() - y.square()
    depth = torch.minimum(depth, (usable_sq - .025**2).clamp_min(1.e-6).sqrt())
    max_x = (usable_sq - depth.square()).clamp_min(1.e-6).sqrt()
    return torch.stack((x.clamp(-max_x, max_x), y, -depth), -1)


def _feet(proprio, command, phase):
    """Four sole/hub centre targets relative to their respective hip axes."""
    curve, model, footprint_x, footprint_y, reach_sq = _geometry(proprio.device)
    _, wave, progress = curve.clock(phase)
    x, y, sin_heading, cos_heading, seconds = command.unbind(-1)
    distance = (x.square() + y.square()).sqrt()
    activity = (distance / waypoint.RADIUS).clamp_max(1.) * (seconds > 0.)
    bearing_sin = y / distance.clamp_min(1.e-6)
    bearing_cos = (x / distance.clamp_min(1.e-6)).clamp(-1., 1.)
    drive = (x / waypoint.RADIUS).clamp(0., 1.)
    # Yaw and a small transverse step keep the whole body inside the fan lane.
    angle = .75 * torch.atan2(bearing_sin, bearing_cos) + .25 * torch.atan2(sin_heading, cos_heading)
    turn = (_MAX_TURN * (1.8 * angle).tanh() - .055 * proprio[..., 2]).clamp(-_MAX_TURN, _MAX_TURN)
    side_step = _MAX_SIDE_STEP_M * (y / .45).clamp(-1., 1.)
    stride = drive[..., None] * curve.stride - (activity * turn)[..., None] * footprint_y
    traverse = (activity * turn)[..., None] * footprint_x + (activity * side_step)[..., None]
    progress = progress - .5
    local_x = curve.x + stride * progress + (activity - 1.)[..., None] * curve.center
    lateral = model[4]
    local_y = lateral + traverse * progress

    # Suppress noisy near-upright corrections, restoring full feedback as the
    # measured tilt or gyro predicts a larger deviation. Blend two reachable
    # Cartesian targets before running the leg solver once.
    tilt_rate = torch.stack((proprio[..., 1], -proprio[..., 0]), -1)
    lean = proprio[..., 3:5] + _RATE_LOOKAHEAD_S * tilt_rate
    depth = curve.z - curve.lift * activity[..., None] * wave
    footprint = (footprint_x, footprint_y)
    reach = (lateral, reach_sq)
    quiet = _reachable_targets(local_x, local_y, depth, lean, footprint, reach, _QUIET_GAINS)
    recovery = _reachable_targets(local_x, local_y, depth, lean, footprint, reach, _RECOVERY_GAINS)
    weight = _recovery_weight(lean)
    return torch.lerp(quiet, recovery, weight[..., None, None]), activity


@torch.no_grad()
def nominal_action(proprio, command, home, joint_scale, lo, hi):
    """Return [...,12] normalized angles using the next phase of the 50 Hz clock."""
    if proprio.shape[-1] != 44 or command.shape != (*proprio.shape[:-1], 5):
        raise ValueError("Expected matching 44D proprioception and 5D waypoint commands")
    from t1.leg_ik import _joint_solution

    curve, model, *_ = _geometry(proprio.device)
    phase = torch.atan2(proprio[..., -2], proprio[..., -1]) / math.tau
    phase = (phase + gait.DT * curve.hz) % 1.
    points, activity = _feet(proprio, command, phase)
    angles, valid = _joint_solution(points, torch.isfinite(points).all(-1), model,
                                    (lo.unflatten(-1, (4, 3)), hi.unflatten(-1, (4, 3))))
    active = valid & (activity[..., None] > 0.)
    angles = torch.where(active[..., None], angles, home.unflatten(-1, (4, 3))).flatten(-2)
    previous = home + joint_scale * proprio[..., 30:42]
    angles = previous + (angles - previous).clamp(-_COMMAND_RATE_RAD, _COMMAND_RATE_RAD)
    # Bound the nominal PD request against the 32 Nm servo at deployment gains.
    # This guard uses observed q/qd and does not change the actual drive gains.
    pd_center = home + proprio[..., 6:18] + .05 * proprio[..., 18:30]
    angles = torch.maximum(pd_center - _PD_GUARD_NM / 80.,
                           torch.minimum(pd_center + _PD_GUARD_NM / 80., angles))
    return (angles.clamp(lo, hi) - home) / joint_scale
