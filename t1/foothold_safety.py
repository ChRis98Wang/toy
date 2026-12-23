"""Hard, yaw-aligned landing footprint checks for the static toy course."""

import math

import torch

from .eth.rotations import yaw_mat
from .course import footprint_parts


# Metres. Include a small placement margin and the point test's 1 um tolerance.
_PAD = 0.002 + 1e-6
_FOOT = 0.022 + _PAD
_HALF_LENGTH, _HALF_WIDTH = 0.070 + _PAD, 0.015 + _PAD
_CELL = 0.025
_NX, _NY = 160, 80


def _table(toys, reach, device):
    """Insert every toy into all cells its expanded AABB intersects.

    The table only filters pairs. The final overlap test uses the original
    coordinates, including for points outside the grid (saturated edge cells).
    """
    def cell(x, y):
        i = min(_NX - 1, max(0, math.floor((x + 0.5) / _CELL)))
        j = min(_NY - 1, max(0, math.floor((y + 1.0) / _CELL)))
        return i, j

    cells = [[] for _ in range(_NX * _NY)]
    for t in footprint_parts(toys):
        box = t.kind == "box"
        dx, dy = t.a + reach + 1e-5, (t.b if box else t.a) + reach + 1e-5
        lo, hi = cell(t.x - dx, t.y - dy), cell(t.x + dx, t.y + dy)
        item = (t.x, t.y, t.a, t.b, 1 if box else 2)
        for i in range(lo[0], hi[0] + 1):
            for j in range(lo[1], hi[1] + 1):
                cells[i * _NY + j].append(item)
    slots = max(map(len, cells))
    padded = [row + [(0.,) * 5] * (slots - len(row)) for row in cells]
    return torch.tensor(padded, device=device, dtype=torch.float32)


def refresh_index(task, device):
    """Refresh a resident teacher's tables. False means re-capture its planner.

    A zero kind is ignored by both hit tests. Keep the largest capacity seen
    for each foot type so a sparse layout never shrinks a captured tensor.
    """
    toys = tuple(task.toys)
    tables = (_table(toys, _FOOT, device), _table(toys, math.hypot(_HALF_LENGTH, _HALF_WIDTH), device))
    previous = getattr(task, "_footprint_index", None)
    if previous is None:
        task._footprint_index = (toys, *tables)
        return False
    result = []
    keep = True
    for old, new in zip(previous[1:], tables, strict=True):
        if new.shape[1] > old.shape[1]:
            result.append(new)
            keep = False
        else:
            old.zero_()[:, :new.shape[1]].copy_(new)
            result.append(old)
    task._footprint_index = (toys, *result)
    return keep


def _nearby(xy, table):
    x, y = xy.unbind(-1)
    i = ((x + 0.5) / _CELL).long().clamp_(0, _NX - 1)
    j = ((y + 1.0) / _CELL).long().clamp_(0, _NY - 1)
    tx, ty, a, b, kind = table[i * _NY + j].unbind(-1)
    return x[..., None] - tx, y[..., None] - ty, a, b, kind


def _foot_hit(dx, dy, a, b, kind):
    # Disk vs box uses Euclidean distance to the nearest point, including corners.
    box = (dx.abs() - a).relu().square() + (dy.abs() - b).relu().square() <= _FOOT**2
    disk = dx.square() + dy.square() <= (a + _FOOT).square()
    return ((kind == 1) & box | (kind == 2) & disk).any(-1)


def _wheel_hit(dx, dy, a, b, kind, forward):
    # Test the entire projected wheel rectangle, including both ends and sides.
    c, s = forward[..., None, None, :].unbind(-1)
    along, across = (c * dx + s * dy).abs(), (c * dy - s * dx).abs()
    disk = (along - _HALF_LENGTH).relu().square() + (across - _HALF_WIDTH).relu().square() <= a.square()
    # Separating axes are the two world axes and the two wheel axes.
    c, s = c.abs(), s.abs()
    box = (
        (dx.abs() <= a + c * _HALF_LENGTH + s * _HALF_WIDTH)
        & (dy.abs() <= b + s * _HALF_LENGTH + c * _HALF_WIDTH)
        & (along <= _HALF_LENGTH + c * a + s * b)
        & (across <= _HALF_WIDTH + s * a + c * b)
    )
    return ((kind == 1) & box | (kind == 2) & disk).any(-1)


@torch.no_grad()
def footprint_safe(task, candidates, R, leg=None):
    """Check [..., 4, K, 2] world candidates, or [..., K, 2] with explicit leg IDs.

    Returns a boolean mask. The static layout index is shared by repeated real
    and imagined steps. The compact path uses the larger wheel search radius.
    """
    toys = tuple(getattr(task, "toys", ()))
    if not toys:
        footprint = getattr(task, "toy_footprint", None)
        if footprint is not None:
            return ~footprint.contains(candidates)
        return torch.isfinite(candidates).all(-1)

    index = getattr(task, "_footprint_index", None)
    if index is None or index[0] != toys or index[1].device != candidates.device:
        front = _table(toys, _FOOT, candidates.device)
        rear = _table(toys, math.hypot(_HALF_LENGTH, _HALF_WIDTH), candidates.device)
        task._footprint_index = index = (toys, front, rear)
    _, front, rear = index
    forward = yaw_mat(R)[..., :2, 0]
    if leg is None:
        feet = _foot_hit(*_nearby(candidates[..., :2, :, :], front))
        wheels = _wheel_hit(*_nearby(candidates[..., 2:, :, :], rear), forward[..., None, :])
        hit = torch.cat((feet, wheels), dim=-2)
    else:
        neighbors = _nearby(candidates, rear)
        hit = torch.where(leg[..., None] < 2, _foot_hit(*neighbors), _wheel_hit(*neighbors, forward))
    return torch.isfinite(candidates).all(-1) & ~hit
