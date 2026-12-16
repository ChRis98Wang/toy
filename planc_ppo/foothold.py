"""Batched two-leg target search on a flat floor with finite toy footprints.

Toys [batch, toy, 6] contain x, y, half-X/radius, half-Y, height, kind.
Kinds 0/1/2 are padding, box and round. Cylinders are conservatively enclosed
by their exact world-axis extents. Sloped contacts and rotating boxes require
a different geometry adapter.
"""

import torch

from .reference import axes, kinematics, radii, rotate, swing


def _cylinder_extent(axis, radius, half_width):
    return (axis.abs() * half_width + (1-axis.square()).clamp_min(0).sqrt()*radius)


def _gap(center, half, toys):
    """Signed XY separation from boxes/discs with a vertical interval test."""
    if toys.shape[1] == 0:
        return center.new_full(center.shape[:-1], 1.)
    shape = [len(center)] + [1]*(center.ndim-2) + [toys.shape[1], 6]
    x, y, a, b, h, kind = toys.reshape(shape).unbind(-1)
    dx = (center[..., 0, None] - x).abs() - half[..., 0, None]
    dy = (center[..., 1, None] - y).abs() - half[..., 1, None]
    box = torch.maximum(dx-a, dy-b)
    disc = (dx.relu().square() + dy.relu().square()).sqrt() - a
    xy = torch.where(kind == 1, box, disc)
    dz = center[..., 2, None] - half[..., 2, None] - h
    return torch.maximum(xy, dz).masked_fill(kind == 0, torch.inf).amin(-1)


def _foot_boxes(sole, axle):
    r = radii(sole)
    w = sole.new_tensor([.0125,.0125,.015,.015])
    center = sole.clone()
    center[..., 2] += r
    extent = _cylinder_extent(axle, r[:, None], w[:, None])
    return center, extent


def safe_landing(feet, yaw, toys, *, axle=None, margin=0.):
    """Check full projected footprint at touchdown, with optional tracking margin."""
    if axle is None:
        axle = axes(yaw).view(-1, *([1]*(feet.ndim-2)), 3).expand_as(feet)
    sole = feet.clone()
    sole[..., 2] = 0
    return (_gap(*_foot_boxes(sole, axle), toys) > margin + 1e-6) & feet.isfinite().all(-1)


def _sweep(base, yaw, feet, goals, active, toys, velocity, duration, margin, lift):
    """Try the lowest clear arc. Sample the forefoot, rim, hub and shank.

    Three shank boxes follow analytic IK. This is a finite-sample filter.
    Solver contacts at 500 Hz remain the final collision check.
    """
    b, k = goals.shape[:2]
    heights = goals.new_tensor((lift, lift+.025, lift+.05)) if toys.shape[1] else goals.new_tensor((lift,))
    u = torch.linspace(0., 1., 7, device=goals.device, dtype=goals.dtype)
    t = u.view(1,1,1,-1,1)
    src = feet[:, None, None, None]
    dst = goals[:, :, None, None]
    plan_height = heights.view(1,1,-1,1,1)
    paths, _ = swing(src.expand_as(dst), dst, t, torch.ones_like(t), plan_height)
    # [B, K, arc, sample, leg, xyz]
    body = base[:, None, None, None] + (velocity*duration[:, None])[:, None, None, None] * t
    ok, axle, knee, down = kinematics(body, yaw, paths)
    if toys.shape[1]:
        center, half = _foot_boxes(paths, axle)
        ok &= _gap(center, half, toys) > margin
        # Hub is inboard of its tyre centre by 58.415 mm in the reference MJCF.
        offset = paths.new_tensor([-.058415,.058415]).view(2,1)
        axis = axle[..., 2:, :]
        hubs = center[..., 2:, :] + axis * offset
        ok[..., 2:] &= _gap(hubs, _cylinder_extent(axis,.04,.025), toys) > margin
        forward = torch.linalg.cross(down, axle)
        # The two front shank boxes have 0.05 rad local Y / Z rotations.
        wy = paths.new_tensor((.05,0.,0.,0.))[:,None]
        wz = paths.new_tensor((0.,.05,0.,0.))[:,None]
        dx = forward*wy.cos() + down*wy.sin()
        dy = axle*wz.cos() - dx*wz.sin()
        dx = dx*wz.cos() + axle*wz.sin()
        dz = down*wy.cos() - forward*wy.sin()
        side = .03*dx.abs() + .02*dy.abs()
        span = paths.new_tensor((.095,.095,.105,.105))[:, None]
        section = span/3.
        ext = side + dz.abs()*section
        for j in (-2,0,2):
            part = knee + .08*down + j*section*dz
            ok &= _gap(part, ext, toys) > margin
    clear = ok.all(-2)
    possible = clear.any(2)
    safe = (possible | ~active[:,None]).all(-1)
    arc = heights[clear.long().argmax(2)]
    return safe, arc.masked_fill(~active[:,None], 0.)


@torch.no_grad()
def grid_candidates(base, yaw, speed, until, *, frequency=1.65, duty=.60):
    """The exact touchdown search lattice, also used by fixed-layout tests."""
    b = len(base)
    nominal = base.new_tensor([[.18,.16615,0],[.18,-.16615,0],
                                [-.18,.134065,0],[-.18,-.134365,0]])
    v = torch.stack((speed, torch.zeros_like(speed), torch.zeros_like(speed)), -1)
    velocity = rotate(v, yaw)
    body = base + velocity*until[:,None]
    nominal = nominal.expand(b,-1,-1).clone()
    # Same nominal phase lead as the speed-conditioned T1 trot.
    nominal[..., 0] += (.5*(2*speed*duty/frequency).clamp(-.18,.18)
                        - .055*(speed/.20).clamp(-1,1))[:,None]
    grid = torch.linspace(-1.,1.,7,device=base.device,dtype=base.dtype)
    dx, dy = torch.meshgrid(.09*grid,.075*grid,indexing="ij")
    offsets = torch.stack((dx, dy, torch.zeros_like(dx)), -1).reshape(49,3)
    candidate = body[:,None,None] + rotate(nominal[:,None] + offsets[:,None], yaw)
    candidate[..., 2] = 0.
    reachable, axle, _, _ = kinematics(body[:,None], yaw, candidate)
    rolling = (velocity*duty/frequency)[:,None,None]
    at_lift = candidate.clone()
    at_lift[:,:,2:] += rolling
    reachable &= kinematics(body[:,None] + rolling[:,0], yaw, at_lift)[0]
    return body, velocity, offsets, candidate, reachable, axle, rolling


@torch.no_grad()
def pairs(base, yaw, feet, active, toys, speed, until, *, frequency=1.65, duty=.60,
          lift=.079, margin=.006, keep=4):
    """Return goals[B,K,4,3], mask[B,K], cost[B,K] and arc heights[B,K,4].

    The inactive diagonal stays at its current contact positions. Also reserve
    one reachable landing for each leg of the next group. Search is run only
    for the rows that cross a lift boundary by the caller.
    """
    if not 1 <= keep <= 4:
        raise ValueError("Keep 1..4 candidates for timed force planning")
    body, velocity, offsets, candidate, reachable, axle, rolling = grid_candidates(
        base, yaw, speed, until, frequency=frequency, duty=duty)
    projection, half = _foot_boxes(candidate, axle)
    # Swept bounding box over one expected support interval, rear wheels only.
    projection[:,:,2:] += .5 * rolling
    half[:,:,2:] += .5 * rolling.abs()
    gap = _gap(projection, half, toys)
    # Group 2 will land half a cycle later. Its availability is a hard guard.
    lookahead = projection + (velocity*.5/frequency)[:,None,None]
    future = ((_gap(lookahead, half, toys) > margin) & reachable).any(1)
    reserve = (active | future).all(-1)
    invalid = ~reachable | (gap <= margin)
    penalty = 35*offsets.square().sum(-1)[None,:,None] + 4*(.03 - gap).relu()
    values, idx = penalty.masked_fill(invalid, torch.inf).topk(6, dim=1, largest=False)
    pool = candidate.gather(1, idx[...,None].expand(-1,-1,-1,3))
    # Active pair always has one front leg and one rear leg.
    front, rear = active[:,:2], active[:,2:]
    cf = torch.where(front[:,None], values[:,:,:2], 0.).sum(-1)
    cr = torch.where(rear[:,None], values[:,:,2:], 0.).sum(-1)
    # Distance to the predicted diagonal support segment at stance entry.
    # A dynamically moving base needn't lie exactly on the two-point line.
    rel = pool - body[:,None,None]
    f = (rel[:,:,:2,:2] * front[:,None,:,None]).sum(-2)[:,:,None]
    r = (rel[:,:,2:,:2] * rear[:,None,:,None]).sum(-2)[:,None]
    segment = r-f
    ratio = -(f * segment).sum(-1) / segment.square().sum(-1).clamp_min(1.e-6)
    dist2 = (f+ratio[...,None]*segment).square().sum(-1)
    support = (ratio > 0.) & (ratio < 1.) & (dist2 < .10**2)
    cost = (cf[:,:,None] + cr[:,None,:] + 12.*dist2).masked_fill(~support,torch.inf)
    valid_group = (active == active.flip(-1)).all(-1) & (front.sum(-1) == 1)
    score, pi = cost.flatten(1).topk(keep, largest=False)
    pick = torch.stack((pi//6,pi//6,pi%6,pi%6),-1)
    goals = pool.gather(1, pick[...,None].expand(-1,-1,-1,3))
    goals = torch.where(active[:,None,:,None], goals, feet[:,None])
    passed, heights = _sweep(base,yaw,feet,goals,active,toys,velocity,until,margin,lift)
    allowed = passed & reserve[:,None] & valid_group[:,None] & score.isfinite()
    return goals, allowed, score + .5*heights.sum(-1), heights
