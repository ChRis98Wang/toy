"""Causal ToF coverage and one student-owned XY target per swing."""
import math

import torch

from .foot_memory import TTL
from .gait import DT
from .locked_plan import _rotate, _smooth

# Grid pitch is 30 x 25 mm. One observation may support a nearby centre,
# never all 49 cells. Vetoes cover the front disk or the entire rear rim.
SUPPORT_RADIUS_M = .022
LOCK_VERSION = "visible_swing_v1"
LOCK_SIZE = 4 * 3  # four independent (heading-frame XY, confidence) tuples


@torch.no_grad()
def cell_evidence(read, centres, xy):
    """Return signed evidence for each cell. Unknown is exactly zero.

    The 32 sensor slots carry four support and four veto points per leg.
    Use the separable grid axes to avoid a [T,N,4,49,8,2] expansion. A
    positive observation is evidence at the centre, not proof of clearance.
    """
    slots = read.unflatten(-1, (2, 4, 4, 4))
    x, y, score, age = slots.unbind(-1)
    grid = xy.view(7, 7, 2)
    dx = (x - centres[..., None, :, None, 0]).unsqueeze(-2) - grid[:, 0, 0, None]
    dy = (y - centres[..., None, :, None, 1]).unsqueeze(-2) - grid[0, :, 1, None]
    valid = (age >= 0.) & (age < TTL) & (score.abs() <= 1.)
    quality = torch.where(valid, score * (1. - age / TTL), 0.)
    sx, vx = dx.unbind(-4)
    sy, vy = dy.unbind(-4)
    support, veto = quality.unbind(-3)
    near = sx.square().unsqueeze(-2) + sy.square().unsqueeze(-3) <= SUPPORT_RADIUS_M**2
    confidence = torch.where(near, support[..., None, None, :], 0.).amax(-1).clamp_min_(0.)
    disk = vx[..., :2, :, :].square().unsqueeze(-2) + vy[..., :2, :, :].square().unsqueeze(-3) <= .025**2
    wheel = ((vx[..., 2:, :, :].abs() <= .073).unsqueeze(-2)
             & (vy[..., 2:, :, :].abs() <= .018).unsqueeze(-3))
    blocked = (torch.cat((disk, wheel), -4) & (veto < 0.)[..., None, None, :]).any(-1)
    return confidence.masked_fill_(blocked, -1.).flatten(-2)


@torch.no_grad()
def timing(sensors, phase, frequency):
    sine, cosine = sensors[..., 42:44].unbind(-1)
    valid = ((sine != 0.) | (cosine != 0.))[..., None]
    prior = (torch.atan2(sine, cosine)[..., None] / math.tau + phase - .05).remainder(1.)
    u = (prior + frequency * DT).remainder(1.)
    lift = valid & (u < prior)
    elapsed = (u - .40) / frequency
    active = valid & (elapsed < .08)
    # Reach full authority at scheduled touchdown; allow 80 ms to unload.
    gate = _smooth(u / .40) * (1. - _smooth((elapsed - DT) / (.08 - DT)))
    return lift, active, gate


@torch.no_grad()
def advance(initial, proposal, lift, active, step):
    """Express the fixed target in the new body frame at each 50 Hz tick."""
    previous = initial.unflatten(-1, (4, 3))
    carried = _rotate(previous[..., :2] - step[:, None, :2], step[:, 2:3])
    old = torch.cat((carried, previous[..., 2:]), -1)
    lock = torch.where(lift[..., None], proposal, old)
    return torch.where((active & (lock[..., 2] > 0.))[..., None], lock, 0.)


@torch.no_grad()
def replay(initial, proposal, lift, active, motion, done):
    """Gather the last lift in each lane, then undo the current odometry pose.

    Prefix motion starts at the incoming lock's origin and resets after
    each terminal observation. Explicit erase records prevent a blind lift,
    a stance or an episode boundary from reviving a previous target.
    """
    reset = torch.cat((torch.zeros_like(done[:1]), done[:-1]), 0)[..., None]
    ticks = torch.arange(1, len(done) + 1, device=done.device)[:, None, None]
    source = torch.where(lift | ~active | reset, ticks, 0).cummax(0).values
    position, yaw = motion[..., None, :2], motion[..., 2:3]
    anchored = _rotate(proposal[..., :2], -yaw) + position
    weight = torch.where(lift, proposal[..., 2], 0.)
    writes = torch.cat((anchored, weight[..., None]), -1)
    values = torch.cat((initial.unflatten(-1, (4, 3))[None], writes), 0)
    lock = values.gather(0, source[..., None].expand(*source.shape, 3))
    xy = _rotate(lock[..., :2] - position, yaw)
    return torch.where(lock[..., 2:] > 0., torch.cat((xy, lock[..., 2:]), -1), 0.)
