"""Hard, yaw-aligned landing footprint checks for the static toy course."""

import math

import torch

from .eth.rotations import yaw_mat
from .course import footprint_parts


# Metres. Same standing geometry and 1 um tolerance as K-Wheel-Risk labels.
PAD = 0.002 + 1e-6
TIRE_RADIUS, TIRE_HALF_WIDTH = .070, .015
HUB_RADIUS, HUB_HALF_WIDTH = .040, .025
HUB_OFFSET = .058415  # Inwards from the tyre centre, -Y for RL and +Y for RR.
_FOOT = 0.022 + PAD
_HALF_LENGTH, _HALF_WIDTH = TIRE_RADIUS + PAD, TIRE_HALF_WIDTH + PAD
_CELL = 0.025
_NX, _NY = 160, 80


def _table(parts, reach, device, *, hub=False):
    """Insert every toy into all cells its expanded AABB intersects.

    The table only filters pairs. The final overlap test uses the original
    coordinates, including for points outside the grid (saturated edge cells).
    """
    def cell(x, y):
        i = min(_NX - 1, max(0, math.floor((x + 0.5) / _CELL)))
        j = min(_NY - 1, max(0, math.floor((y + 1.0) / _CELL)))
        return i, j

    cells = [[] for _ in range(_NX * _NY)]
    for t in parts:
        box = t.kind == "box"
        dx, dy = t.a, t.b if box else t.a
        item = (t.x, t.y, t.a, t.b, 1 if box else 2)
        if hub:
            # At a standing wheel, the housing axis is 70 mm above ground.
            # Extrude curved toys up to peak height as a conservative bound.
            length2 = (HUB_RADIUS + PAD)**2 - max(TIRE_RADIUS - t.h, 0.)**2
            if length2 < 0:
                continue
            item += (math.sqrt(length2),)
        dx, dy = dx + reach + 1e-5, dy + reach + 1e-5
        lo, hi = cell(t.x - dx, t.y - dy), cell(t.x + dx, t.y + dy)
        for i in range(lo[0], hi[0] + 1):
            for j in range(lo[1], hi[1] + 1):
                cells[i * _NY + j].append(item)
    slots = max(map(len, cells))
    if slots == 0:
        return None
    empty = (0.,) * (5 + hub)
    padded = [row + [empty] * (slots - len(row)) for row in cells]
    return torch.tensor(padded, device=device, dtype=torch.float32)


def refresh_index(task, device):
    """Refresh a resident teacher's tables. False means re-capture its planner.

    A zero kind is ignored by both hit tests. Keep the largest capacity seen
    for each foot type so a sparse layout never shrinks a captured tensor.
    """
    toys = tuple(task.toys)
    parts = tuple(footprint_parts(toys))
    v2 = getattr(task, "teacher_v2", False)
    tables = (_table(parts, _FOOT, device), _table(parts, math.hypot(_HALF_LENGTH, _HALF_WIDTH), device),
              _table(parts, math.hypot(HUB_RADIUS + PAD, HUB_HALF_WIDTH + PAD), device, hub=True) if v2 else None)
    previous = getattr(task, "_footprint_index", None)
    if previous is None or previous[-1] != v2:
        task._footprint_index = (toys, *tables, v2)
        return False
    result = []
    keep = True
    for old, new in zip(previous[1:-1], tables, strict=True):
        if old is None or new is None:
            result.append(new)
            keep = keep and old is new
        elif old.shape[-1] != new.shape[-1] or new.shape[1] > old.shape[1]:
            result.append(new)
            keep = False
        else:
            old.zero_()[:, :new.shape[1]].copy_(new)
            result.append(old)
    task._footprint_index = (toys, *result, v2)
    return keep


def _nearby(xy, table):
    x, y = xy.unbind(-1)
    i = ((x + 0.5) / _CELL).long().clamp_(0, _NX - 1)
    j = ((y + 1.0) / _CELL).long().clamp_(0, _NY - 1)
    tx, ty, a, b, kind, *extra = table[i * _NY + j].unbind(-1)
    dx, dy = x[..., None] - tx, y[..., None] - ty
    return dx, dy, a, b, kind, extra


def _foot_hit(dx, dy, a, b, kind, extra):
    # Disk vs box uses Euclidean distance to the nearest point, including corners.
    box = (dx.abs() - a).relu().square() + (dy.abs() - b).relu().square() <= _FOOT**2
    disk = dx.square() + dy.square() <= (a + _FOOT).square()
    return ((kind == 1) & box | (kind == 2) & disk).any(-1)


def _wheel_hit(dx, dy, a, b, kind, extra, forward, *, hub=False):
    # Retain the strict planar tyre guard even at low toy heights. The housing
    # projection depends on toy height and can be absent on low-only layouts.
    length = extra[-1] if hub else _HALF_LENGTH
    width = HUB_HALF_WIDTH + PAD if hub else _HALF_WIDTH
    c, s = forward[..., None, None, :].unbind(-1)
    along, across = (c * dx + s * dy).abs(), (c * dy - s * dx).abs()
    disk = (along - length).relu().square() + (across - width).relu().square() <= a.square()
    # Separating axes are the two toy axes and the two wheel axes.
    c, s = c.abs(), s.abs()
    box = (
        (dx.abs() <= a + c * length + s * width)
        & (dy.abs() <= b + s * length + c * width)
        & (along <= length + c * a + s * b)
        & (across <= width + s * a + c * b)
    )
    return ((kind == 1) & box | (kind == 2) & disk).any(-1)


@torch.no_grad()
def footprint_safe(task, candidates, R, leg=None):
    """Check [..., 4, K, 2] world candidates, or [..., K, 2] with explicit leg IDs.

    Returns a boolean mask. The static layout index is shared by repeated real
    and imagined steps. The compact path uses the larger wheel search radius.
    """
    toys = tuple(getattr(task, "toys", ()))
    v2 = getattr(task, "teacher_v2", False)
    valid = torch.isfinite(candidates).all(-1)
    if v2:
        finite_heading = torch.isfinite(R[..., :2, 0]).all(-1)
        valid = valid & (finite_heading[..., None, None] if leg is None else finite_heading[..., None])
    if not toys:
        footprint = getattr(task, "toy_footprint", None)
        if footprint is not None:
            return valid & ~footprint.contains(candidates)
        return valid

    index = getattr(task, "_footprint_index", None)
    if index is None or index[0] != toys or index[1].device != candidates.device or index[4] != v2:
        refresh_index(task, candidates.device)
        index = task._footprint_index
    _, front, rear, hub, _ = index
    heading = yaw_mat(R)
    forward = heading[..., :2, 0]
    if leg is None:
        feet = _foot_hit(*_nearby(candidates[..., :2, :, :], front))
        xy = candidates[..., 2:, :, :]
        wheels = _wheel_hit(*_nearby(xy, rear), forward[..., None, :])
        if hub is not None:
            left = heading[..., :2, 1] * HUB_OFFSET
            housing = xy + torch.stack((-left, left), -2).unsqueeze(-2)
            wheels |= _wheel_hit(*_nearby(housing, hub), forward[..., None, :], hub=True)
        hit = torch.cat((feet, wheels), dim=-2)
    else:
        neighbors = _nearby(candidates, rear)
        wheels = _wheel_hit(*neighbors, forward)
        if hub is not None:
            left = heading[..., :2, 1] * HUB_OFFSET
            housing = candidates + torch.where(leg[..., None] == 2, -left, left).unsqueeze(-2)
            wheels |= _wheel_hit(*_nearby(housing, hub), forward, hub=True)
        hit = torch.where(leg[..., None] < 2, _foot_hit(*neighbors), wheels)
    return valid & ~hit
