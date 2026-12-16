"""Functional, world-frame swing reference shared by the solver and TGI.

Snapshot per leg: [goal world x,y, flag, lift-off world x,y,z, extra height].
The flag is 0 before initialization, +1 for a legal goal and -1 when blocked.
No mutable controller state lives in the learner. A mid-swing imagination
starts from the same snapshot as its source transition.
"""

import torch

from . import leg_ik
from .eth.rotations import yaw_mat

CONTRACT = "world_ik_v1"
WIDTH = 7
DT = 0.020


@torch.no_grad()
def reachable(candidates, p, R):
    """Grid IK at the anticipated landing pose, with per-leg lead removed."""
    xy = candidates.transpose(-3, -2)
    xyz = torch.cat((xy, torch.zeros_like(xy[..., :1])), dim=-1)
    _, valid, _ = leg_ik.solve(p.unsqueeze(-2), R.unsqueeze(-3), xyz)
    return valid.transpose(-1, -2)


def timing(task, phase):
    g = task.gait
    u = g._leg_phase(task.advance(phase))
    swing = 1. - g.duty
    # Detect the actual wrap exactly once, even at a floating-point phase boundary.
    fresh = u < g._leg_phase(phase)
    keep = ~fresh & (u < swing + 0.08 * g.hz)
    return u, swing, fresh, keep


@torch.no_grad()
def extra_lift(task, start_xyz, goal_xy, R):
    """Freeze terrain clearance for the full swing, including descent."""
    clearance = getattr(task, "landing_clearance", None)
    start = start_xyz[..., :2]
    if clearance is not None and hasattr(clearance, "lift"):
        return clearance.lift(task, start, goal_xy, R)
    if task.gait.name == "trot" and task.reward_profile == "trot-clearance":
        along = torch.linspace(0., 1., 17, device=R.device, dtype=R.dtype)[:, None]
        path = torch.lerp(start[..., None, :], goal_xy[..., None, :], along)
        footprint = task.footprint @ yaw_mat(R)[..., None, :2, :2].transpose(-1, -2)
        peak = task.hm.query_nearest(path.unsqueeze(-2) + footprint.unsqueeze(-3)).amax((-1, -2))
        boost = (peak / .035).clamp(0., 1.)
        return boost * boost.new_tensor([.042, .042, task.gait.extra_lift, task.gait.extra_lift])
    # Older gaits have no clearance field. Sweep a strip along the path.
    along = torch.linspace(0., 1., 13, device=R.device, dtype=R.dtype)[:, None]
    side = R.new_tensor([-.030, -.015, 0., .015, .030])[:, None]
    path = torch.lerp(start[..., None, :], goal_xy[..., None, :], along)
    points = path[..., None, :] + side * yaw_mat(R)[..., None, None, None, :2, 1]
    return task.hm.query(points).amax((-2, -1)).clamp(0., getattr(task.gait, "extra_lift", .035))


def prepare(task, S, phase, held=None, *, placement=True, clearance=True):
    """Select once on lift-off and carry both ends of the curve through touchdown."""
    p, R = S[:2]
    g = task.gait
    lock = None if held is None else held[..., :3]
    if placement:
        choice = task.aim(p, R, phase, lock)
    else:
        heading = yaw_mat(R)[..., :2, :2]
        xy = p[..., None, :2] + task.nominal @ heading.transpose(-1, -2)
        xy = xy + (1. - g.duty) * g.speed / g.hz * heading[..., None, :, 0]
        choice = torch.cat((xy, torch.ones_like(xy[..., :1])), -1)
    start = task.feet(S)
    end = torch.where(choice[..., 2:] > 0, choice[..., :2], start[..., :2])
    extra = extra_lift(task, start, end, R) if clearance else torch.zeros_like(start[..., 2])
    # A newly initialized stance leg has no preceding swing. Keep nominal
    # support until its first lift rather than tracking a fictitious landing.
    u, swing, _, keep = timing(task, phase)
    extra = extra.masked_fill(u >= swing, -1.)
    plan = torch.cat((choice, start, extra[..., None]), -1)
    if held is not None and held.shape[-1] == WIDTH:
        keep = keep & (held[..., 2] != 0)
        plan = torch.where(keep[..., None], held, plan)
    return plan


def limit_action(task, next_phase, encoded_action):
    """Only bound the combined command by physical joint and actuator limits."""
    lo, hi = leg_ik.limits(encoded_action)
    nominal = task.gait.reference(next_phase)
    return encoded_action.clamp((lo.flatten() - nominal) / task.scale,
                                (hi.flatten() - nominal) / task.scale)


def compose(task, S, phase, plan, residual, *, return_base=False):
    """World IK + bounded policy correction, encoded for the existing 12-D WM.

    Never clip the IK component to the policy's unit box. Only the correction
    uses this box. On an invalid leg the policy retains its nominal gait base.
    """
    g = task.gait
    p, R = S[:2]
    next_phase = task.advance(phase)
    nominal = g.reference(next_phase)
    u, swing, _, _ = timing(task, phase)
    t = (u / swing).clamp(0., 1.)
    # Cubic Bezier (P0,P0,P1,P1) in XY and a quartic bump in Z. Preserve
    # earlier forefoot reach and the four-beat timing of the cat presets.
    if hasattr(g, "swing"):
        blend = g.swing(next_phase)[2]
    else:
        tau = g._reach_time(t) if hasattr(g, "_reach_time") else t
        blend = tau.square() * (3. - 2. * tau)
    bump = (4. * t * (1. - t)).square()
    start = plan[..., 3:6]
    xy = torch.lerp(start[..., :2], plan[..., :2], blend[..., None])
    extra = plan[..., 6]
    if g.name == "trot" and task.reward_profile == "trot-clearance":
        # Preserve the broader forefoot arc during ascent and descent.
        extra = torch.cat((extra[..., :2] * (1.75 - .75 * bump[..., :2]), extra[..., 2:]), -1)
    z = start[..., 2] * (1. - blend) + (g.lift + extra) * bump
    feet = torch.cat((xy, z[..., None]), -1)
    ik, feasible, _ = leg_ik.solve(p, R, feet)
    # Ease back into the branch-specific support stroke after touchdown.
    # Wheels are free to roll. Neither wheel spin is an action.
    age = ((u - swing) / g.hz).clamp_min(0.)
    # Hold through the entire first sampled landing interval, even when
    # the continuous touchdown instant falls between two control ticks.
    release = ((age - DT) / (.08 - DT)).clamp(0., 1.)
    weight = 1. - release.square() * (3. - 2. * release)
    weight = torch.where(plan[..., 6] < 0., 0., weight)
    valid = (weight == 0.) | ((plan[..., 2] > 0) & feasible)
    mix = torch.where(valid, weight, 0.)[..., None]
    base = torch.lerp(nominal.unflatten(-1, (4, 3)), ik, mix).flatten(-2)
    lo, hi = leg_ik.limits(nominal)
    target = (base + task.scale * residual.clamp(-1., 1.)).clamp(lo.flatten(), hi.flatten())
    result = (target - nominal) / task.scale, valid
    if return_base:
        return *result, (base - nominal) / task.scale
    return result
