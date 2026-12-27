"""Standing rear wheel assembly geometry for simulator support labels."""
import math

import torch

# Metres. Both coaxial cylinders sit one tire radius above flat ground.
TIRE_RADIUS, TIRE_HALF_WIDTH = .070, .015
HUB_RADIUS, HUB_HALF_WIDTH = .040, .025
HUB_OFFSET = .058415  # Inboard along the axle, -Y for RL and +Y for RR.
PAD = .002 + 1.e-6  # Same placement margin and tolerance as foothold_safety.

_CELL, _NX, _NY = .05, 80, 60
_PAIR_LIMIT = 1 << 20


def _half_length(radius, top):
    """Largest forward extent of the padded cylinder at or below the toy top."""
    d2 = (radius + PAD)**2 - max(TIRE_RADIUS - top, 0.)**2
    return math.sqrt(d2) if d2 >= 0. else -1.


def _table(toys, device):
    """Index the yaw-independent reach of both cylinders once per layout."""
    from t1.course import footprint_parts

    def cell(x, y):
        i = min(_NX - 1, max(0, math.floor((x + .5) / _CELL)))
        j = min(_NY - 1, max(0, math.floor((y + 1.5) / _CELL)))
        return i, j

    cells = [[] for _ in range(_NX * _NY)]
    for toy in footprint_parts(toys):
        # Boxes and vertical cylinders retain their exact footprints. Extrude
        # rounded toys to peak height, conservatively covering sloped edges.
        box = toy.kind == "box"
        a, b = toy.a, toy.b if box else toy.a
        tire = _half_length(TIRE_RADIUS, toy.h)
        hub = _half_length(HUB_RADIUS, toy.h)
        reach = math.hypot(tire, TIRE_HALF_WIDTH + PAD)
        if hub >= 0.:
            reach = max(reach, math.hypot(hub, HUB_OFFSET + HUB_HALF_WIDTH + PAD))
        reach += 1.e-5  # Keep grid boundary roundoff out of the narrow phase.
        lo = cell(toy.x - a - reach, toy.y - b - reach)
        hi = cell(toy.x + a + reach, toy.y + b + reach)
        item = (toy.x, toy.y, a, b, box, tire, hub)
        for i in range(lo[0], hi[0] + 1):
            for j in range(lo[1], hi[1] + 1):
                cells[i * _NY + j].append(item)
    slots = max(map(len, cells))
    empty = (0., 0., 0., 0., False, -1., -1.)
    return torch.tensor([row + [empty] * (slots - len(row)) for row in cells],
                        dtype=torch.float32, device=device)


def _hit(centre, forward, tx, ty, a, b, box, length, width):
    dx, dy = tx - centre[..., 0, None], ty - centre[..., 1, None]
    c, s = forward[:, None, None, None].unbind(-1)
    along = (c * dx + s * dy).abs()
    across = (c * dy - s * dx).abs()
    # Disk against a rectangle, including its corners.
    disk = (along - length).relu().square() + (across - width).relu().square() <= a.square()
    # Separating axes of the world box and the yawed cylinder projection.
    c, s = c.abs(), s.abs()
    rect = ((dx.abs() <= a + c * length + s * width)
            & (dy.abs() <= b + s * length + c * width)
            & (along <= length + c * a + s * b)
            & (across <= width + s * a + c * b))
    return ((length >= 0.) & torch.where(box, rect, disk)).any(-1)


@torch.no_grad()
def wheel_clear(task, points, rotation):
    """One [N, 2, C] clear mask for [N, RL/RR, C, xy] standing wheel centres.

    Use only on simulator support queries. Intersect with the existing planar
    tire guard, which also excludes low toys near the tips of the tread.
    """
    clear = torch.isfinite(points).all(-1)
    clear &= torch.isfinite(rotation[:, :2, :2]).all((-2, -1))[:, None, None]
    toys = tuple(getattr(task, "toys", ()))
    if not toys:
        return clear
    index = getattr(task, "_wheel_clear_index", None)
    if index is None or index[0] != toys or index[1].device != points.device:
        task._wheel_clear_index = index = (toys, _table(toys, points.device))
    table = index[1]
    # Limit temporary pairs even on densely overlapping layouts.
    rows = max(1, _PAIR_LIMIT // max(1, 2 * points.shape[2] * table.shape[1]))
    for start in range(0, len(points), rows):
        part = slice(start, start + rows)
        xy = points[part]
        i = ((xy[..., 0] + .5) / _CELL).long().clamp_(0, _NX - 1)
        j = ((xy[..., 1] + 1.5) / _CELL).long().clamp_(0, _NY - 1)
        tx, ty, a, b, box, tire, hub = table[i * _NY + j].unbind(-1)
        forward = rotation[part, :2, 0]
        left = rotation[part, :2, 1] * HUB_OFFSET
        housing = xy + torch.stack((-left, left), 1)[:, :, None]
        args = forward, tx, ty, a, b, box.bool()
        hit = _hit(xy, *args, tire, TIRE_HALF_WIDTH + PAD)
        hit |= _hit(housing, *args, hub, HUB_HALF_WIDTH + PAD)
        clear[part] &= ~hit
    return clear
