"""Wheel contact kinematics and an implicit passive-axle step for the Cat WM.

Axes and all point velocities are in world coordinates. Each wheel has a flat
floor channel and four object channels (bottom, top, leading, trailing).
"""

import os
from functools import cache

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from . import robot
from .compile_utils import compile_cuda
from .course import Toy, scene_xml
from .wheel_geometry import toy_mu_bounds

SLOTS = 5
# Per contact: clearance, unit normal and point velocity. Extra longitudinal
# height strip per wheel independent of the actor's FPM-centred 9x9 grid.
FEATURES = 2 * (SLOTS * 7 + 9 * 3)


@cache
def axle_properties(*, with_material=False):
    """Read the diagonal of the compiled mass matrix, including any armature."""
    exemplar = Toy("box", 1., 0., .03, .03, .06, "1 1 1 1")
    model = mujoco.MjModel.from_xml_string(scene_xml(robot.robot_xml(), [exemplar]))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    result = []
    for i in robot.WHEEL_INDICES:
        j = model.joint(robot.JOINT_NAMES[i]).id
        dof = model.jnt_dofadr[j]
        unit = np.zeros(model.nv)
        unit[dof] = 1.
        column = np.empty_like(unit)
        mujoco.mj_mulM(model, data, column, unit)
        result.append(float(column[dof]))
    if min(result) <= 0:
        raise ValueError("Both passive axles require positive inertia")
    # Legacy and inactive slots keep the nominal material. A varied scene
    # overrides active toy slots in the geometry pass.
    def friction(wheel, surface):
        a, b = model.geom(wheel).id, model.geom(surface).id
        pa, pb = model.geom_priority[[a, b]]
        ma, mb = model.geom_friction[[a, b], 0]
        return float(max(ma, mb) if pa == pb else (ma if pa > pb else mb))

    mu = [(friction(w, "floor"),) + (friction(w, "toy_000"),) * 4 for w in robot.FOOT_GEOMS[2:]]
    if with_material:
        return tuple(result), tuple(mu), toy_mu_bounds(model, robot.FOOT_GEOMS[2:])
    return tuple(result), tuple(mu)


def with_episode(geo, params):
    """Install sampled axle inertia ratios, floor mu and rolling arm, per lane."""
    if params is None:
        return geo
    wheel = geo["wheel"]
    floor = params[..., 2:3]
    mu = torch.cat((floor.unsqueeze(-1).expand(*floor.shape[:-1], 2, 1),
                    wheel["mu"][..., 1:].expand(*floor.shape[:-1], 2, 4)), -1)
    # Do not mutate the task's nominal tensors or touch any of the toy slots.
    return dict(geo, floor_mu=floor, wheel=dict(
        wheel, inertia=wheel["inertia"] * params[..., :2], mu=mu, rolling_arm=params[..., 3:4],
    ))


def effective_action(task, action, phase, previous_target, delay):
    """Approximate the five PD substeps by their time-averaged target for the WM.

    The previous command is an absolute angle. Express it in the new phase's
    encoding before mixing, including the actual reset command at startup.
    """
    if delay is None:
        return action
    zero = task.targets(task.advance(phase), torch.zeros_like(action))
    previous = (previous_target - zero) / task.scale
    return torch.lerp(action, previous, delay)


def point_velocity(state, org, ax, points, *, return_omega=False):
    """Evaluate rigid-body velocities at the actual support points, including spin."""
    p, _, v, w, _, qd = state
    origins = org[..., 6:, :].unflatten(-2, (2, 4))
    axes = ax[..., 6:, :].unflatten(-2, (2, 4))
    rates = qd[..., 6:].unflatten(-1, (2, 4))
    # Sum angular and translational contributions once per wheel.
    pivot = origins[..., -1, :]
    joint_w = axes * rates.unsqueeze(-1)
    pivot_v = v.unsqueeze(-2) + torch.linalg.cross(w.unsqueeze(-2), pivot - p.unsqueeze(-2))
    pivot_v = pivot_v + torch.linalg.cross(joint_w, pivot.unsqueeze(-2) - origins).sum(-2)
    omega = w.unsqueeze(-2) + joint_w.sum(-2)
    lever = points - pivot.unsqueeze(-2)
    velocity = pivot_v.unsqueeze(-2) + torch.linalg.cross(omega.unsqueeze(-2), lever)
    spin_jac = torch.linalg.cross(axes[..., -1:, :], lever)
    return (velocity, spin_jac, omega) if return_omega else (velocity, spin_jac)


def wheel_inputs(task, state, soles, org, ax, heading):
    constants = robot._geometry(soles.device, soles.dtype)
    centers = soles[..., 2:, :] + constants.down[2:]
    axes = ax[..., constants.wheels, :]
    gap, normal, point, mu = task.wheel_geometry(centers, axes, heading[..., :, 0], nominal_mu=task.wheel_mu)
    velocity, spin_jac, omega = point_velocity(state, org, ax, point, return_omega=True)
    # Transform normals and velocities together, preserving the feature order.
    vectors = torch.cat((normal.flatten(-3, -2), velocity.flatten(-3, -2)), -2)
    features = torch.cat((gap.clamp(-.10, .30).flatten(-2), (vectors @ heading).flatten(-2)), -1)
    # Project the positive rolling direction into the horizontal plane.
    lateral = F.normalize(axes[..., :2], dim=-1, eps=1e-5)
    rolling = torch.stack((lateral[..., 1], -lateral[..., 0]), -1)
    xy = centers[..., None, :2] + (task.wheel_strip[:, :1] * rolling.unsqueeze(-2)
                                 + task.wheel_strip[:, 1:] * lateral.unsqueeze(-2))
    profile = (task.hm.query(xy) - soles[..., 2:, 2:3]).flatten(-2)
    return torch.cat((features, profile), -1), dict(
        gap=gap, normal=normal, point=point, velocity=velocity, spin_jac=spin_jac,
        axle=axes, omega=omega, speed=state[5][..., constants.wheels], inertia=task.axle_inertia,
        damping=task.wheel_kd, mu=mu,
    )


# Regularize the floor rolling disk over the last 0.5 rad/s to rest.
ROLL_EPS = .5


def _can_fuse_spin(free, lever, roll, spin, cross_sq):
    # Keep arbitrary broadcasting and non-float32 tests on the reference path.
    return (free.is_cuda and free.numel() > 0 and free.dtype == torch.float32
            and lever.shape[-1] in (5, 6) and lever.shape[:-1] == free.shape
            and all(t.shape == lever.shape and t.dtype == free.dtype and t.device == free.device
                    for t in (lever, roll, spin, cross_sq))
            and os.environ.get("TOY_FUSED_WM", "1") != "0")


def _implicit_spin(speed, inertia, drag, dt, torque, arm, slip, slope, cap, rolling=None):
    """One scalar monotone solve per axle, with all friction disks active.

    For a constant mean torque, fold five implicit 4 ms damping steps into
    spin and angle response coefficients. Slip is evaluated at end spin
    with the leg motion frozen. Only the scalar root is detached. One
    implicit Newton correction gives d(delta)/dx = -R_x/R_delta.
    """
    h = dt / 5.
    decay = inertia / (inertia + h * drag)
    response = h / (inertia + h * drag)
    spin_gain = response * (1. + decay + decay**2 + decay**3 + decay**4)
    angle_gain = response * (5. + 4.*decay + 3.*decay**2 + 2.*decay**3 + decay**4) / 5.
    free = (torque - drag * speed) * spin_gain
    lever = arm * cap * spin_gain.unsqueeze(-1)
    roll = slope[..., 0] * slip[..., 0]
    spin = slope[..., 0] * arm
    lateral = slope[..., 1] * slip[..., 1]
    if rolling is not None:
        # Treat rolling resistance as one more saturated disk. Only the
        # component along the horizontal axle projection changes with spin.
        axle_xy, omega_xy, limit = rolling
        k = axle_xy.norm(dim=-1)
        axis = F.normalize(axle_xy, dim=-1, eps=1e-8)
        parallel = (omega_xy * axis).sum(-1)
        across = (omega_xy * torch.stack((-axis[..., 1], axis[..., 0]), -1)).sum(-1)
        lever = torch.cat((lever, (k * limit * spin_gain).unsqueeze(-1)), -1)
        roll = torch.cat((roll, (parallel / ROLL_EPS).unsqueeze(-1)), -1)
        spin = torch.cat((spin, (k / ROLL_EPS).unsqueeze(-1)), -1)
        lateral = torch.cat((lateral, (across / ROLL_EPS).unsqueeze(-1)), -1)
    cross_sq = lateral.square()

    def resistance(delta):
        u = roll + spin * delta.unsqueeze(-1)
        scale = (u.square() + cross_sq).clamp_min(1.).rsqrt()
        return (lever * u * scale).sum(-1), scale

    # Equal and opposite, individually saturated contacts can have almost
    # zero net torque. Clipping only after the spin update injects energy.
    with torch.no_grad():
        if _can_fuse_spin(free, lever, roll, spin, cross_sq):
            from .spin_kernel import bisect

            x = bisect(free, lever, roll, spin, cross_sq)
        else:
            bound = lever.sum(-1)
            lo, hi = free - bound, free + bound
            for _ in range(18):
                x = (lo + hi) * .5
                below = x + resistance(x)[0] < free
                lo, hi = torch.where(below, x, lo), torch.where(below, hi, x)
            x = (lo + hi) * .5
        _, scale = resistance(x)
        slope_x = torch.where(scale < 1., cross_sq * scale**3, 1.)
        derivative = 1. + (lever * spin * slope_x).sum(-1)
    delta = x - (x + resistance(x)[0] - free) / derivative
    return delta, dt * (speed + delta * (angle_gain / spin_gain))


def pressure_reference(g, dt, force_scale):
    """Soft normal-contact prior. The WM learns the gain for each contact.

    For object impacts use compression plus closing speed over a fraction
    of the interval. The millimetre transition and gain are initialization
    scales, not measured material stiffness. Floor load has its own scale.
    """
    vn = (g["velocity"] * g["normal"]).sum(-1)
    gap = g["gap"] + (dt * vn).clamp(-.06, 0.)
    floor = torch.sigmoid((.025 - gap[..., :1]) / .008)
    objects = torch.sigmoid((.004 - gap[..., 1:]) / .002)
    gate = torch.cat((floor, objects), -1).masked_fill(g["gap"] >= .30, 0.)
    effective = -g["gap"][..., 1:] - .35 * dt * vn[..., 1:]
    compression = F.softplus(effective.clamp_max(.025) / .0005) * .0005
    reference = torch.cat((torch.ones_like(floor), .12 + 450. * compression), -1)
    return gate, force_scale * reference


@compile_cuda
def _contact_parameters(g, params, dt, force_scale, up, right):
    """Tensor-only part of the contact solve before the detached axle root."""
    n, jac = g["normal"], g["spin_jac"]
    gate, reference = pressure_reference(g, dt, force_scale)
    load = gate * params[..., 0].sigmoid()
    fn = load * F.softplus(params[..., 1]) * reference
    normal_force = fn.unsqueeze(-1) * n
    # Orient the first tangent along the spin Jacobian. This also handles
    # off-centre end-cap contact, where axle cross normal would vanish.
    proj = jac - n * (jac * n).sum(-1, keepdim=True)
    arm = proj.norm(dim=-1)
    spare = torch.linalg.cross(n, torch.where(n[..., 2:].abs() < .9, up, right))
    roll = F.normalize(torch.where(arm[..., None] > 1e-6, proj, spare), dim=-1)
    lateral = torch.linalg.cross(n, roll)
    slip = torch.stack(((g["velocity"] * roll).sum(-1), (g["velocity"] * lateral).sum(-1)), -1)
    slope = 1. + 19. * params[..., 2:4].sigmoid()
    cap = g["mu"] * fn
    normal_torque = (normal_force * jac).sum((-2, -1))
    return gate, load, fn, normal_force, arm, roll, lateral, slip, slope, cap, normal_torque


def solve_wheels(geometry, params, impact_logits, dt, force_scale):
    """Predict normal loads, then resolve shared spin and dissipative traction."""
    g = geometry
    n, jac, speed = g["normal"], g["spin_jac"], g["speed"]
    constants = robot._geometry(n.device, n.dtype)
    gate, load, fn, normal_force, arm, roll, lateral, slip, slope, cap, normal_torque = (
        _contact_parameters(g, params, dt, force_scale, constants.up, constants.x)
    )
    rolling = None
    if "rolling_arm" in g:
        # Ground only. A rolling coefficient is a length (m), so its
        # product with floor normal load is a torque bound (N m).
        rolling = g["axle"][..., :2], g["omega"][..., :2], g["rolling_arm"] * fn[..., 0]
    delta, angle = _implicit_spin(speed, g["inertia"], g["damping"], dt, normal_torque,
                                  arm, slip, slope, cap, rolling)
    end_slip = torch.stack((slip[..., 0] + arm * delta.unsqueeze(-1), slip[..., 1]), -1)
    trial = -slope * end_slip
    tangent = trial * (cap / trial.norm(dim=-1).clamp_min(1.)).unsqueeze(-1)
    force = normal_force + roll * tangent[..., :1] + lateral * tangent[..., 1:]
    torque = (force * jac).sum((-2, -1))
    extra = {}
    if rolling is not None:
        axle_xy, omega_xy, limit = rolling
        end_omega = omega_xy + axle_xy * delta.unsqueeze(-1)
        moment = -end_omega * (limit / end_omega.norm(dim=-1).clamp_min(ROLL_EPS)).unsqueeze(-1)
        torque = torque + (moment * axle_xy).sum(-1)
        extra["rolling_moment"] = F.pad(moment, (0, 1))
    # Separate event supervision includes short impulses missed by mean forces.
    hit = impact_logits.sigmoid() * gate[..., 1:]
    return dict(force=force, load=load, torque=torque, speed=speed + delta, angle=angle,
                hit=hit, slip=slip, end_slip=end_slip, traction=tangent, **extra)


def substitute_spins(vector, spins):
    return torch.cat((vector[..., :9], spins[..., :1], vector[..., 10:13], spins[..., 1:]), -1)


def contact_starts(shuffled, hit, batch_size):
    """Sample distinct on-policy windows. Keep uniform draws when there are no hits."""
    reserve = batch_size // 4
    uniform = batch_size - reserve
    pool = shuffled[uniform:]
    priority = hit.flatten(0, 1).any((-1, -2))[pool].to(torch.int64)
    # Always favor hits in the remaining random permutation. Fill other
    # slots in the original random order, without any CPU synchronization.
    score = priority * pool.numel() - torch.arange(pool.numel(), device=pool.device)
    return torch.cat((shuffled[:uniform], pool[score.topk(reserve).indices]))


def wheel_supervision(wheel, total, toy, hit, force_scale):
    """Match floor thrust and each object sector before forces can cancel."""
    ground = total[..., :1, :] - toy[..., :1, :]
    target = torch.cat((ground, toy), -2)
    active = target.norm(dim=-1) > 1.
    weights = 1. + 3. * active.float()
    force_error = (wheel["force"] - target).norm(dim=-1)
    force_loss = (weights * (force_error / force_scale).square()).sum((-2, -1)) / weights.sum((-2, -1))
    load_loss = F.binary_cross_entropy(
        wheel["load"].clamp(1e-5, 1. - 1e-5), active.float(), reduction="none"
    ).mean((-2, -1))
    # A 4 ms scrape can exceed the event threshold without loading a wheel.
    hit_loss = F.binary_cross_entropy(
        wheel["hit"].clamp(1e-5, 1. - 1e-5), hit.float(), reduction="none"
    ).mean((-2, -1))
    return force_loss, load_loss, hit_loss, force_error.mean((-2, -1))


def rolling_impact(hit, previous):
    """A new over-limit wheel sector cuts imagination even during continuous support."""
    active = hit.detach() >= .5
    return (active & ~previous).any((-2, -1)), active


def any_contact(probabilities):
    """Union of the 2 support, 3 stumble or 4 toy channels of each wheel.

    PyTorch 2.9 prod(dim) backward counts zeros with a synchronizing item().
    The slot count is static. Multiply complements without division so even
    one or several certain contacts have the correct derivative at p=1.
    """
    miss, *rest = (1. - probabilities).unbind(-1)
    for other in rest:
        miss = miss * other
    return 1. - miss


def stumble_cost(hit):
    """Per wheel, charge top/side strikes once per interval even across two sectors."""
    return .40 * any_contact(hit[..., 1:].float()).sum(-1)
