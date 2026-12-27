"""Training-only, height-aware risk at rear wheel centres in the heading grid."""
import torch
from torch.nn import functional as F

from .risk_field import H, RES, W, grid_centres
from .wheel_geometry import HUB_HALF_WIDTH, HUB_OFFSET, HUB_RADIUS, PAD, TIRE_HALF_WIDTH, TIRE_RADIUS


# Limit both the pose batch and the number of pose/raised-sample pairs in scratch.
QUERY_CHUNK = 2048
_PAIR_LIMIT = 1 << 20


def _bounds(centre, extent, size):
    """Half-open range of grid centres in a closed interval, clipped to the crop."""
    lo = (centre - extent).ceil().clamp_(0, size).long()
    hi = (centre + extent).floor().add_(1).clamp_(0, size).long()
    return lo, hi


def _stamp(delta, x_bounds, y_bounds, count):
    """Add one rectangle per raised sample via four corner updates."""
    x0, x1 = (i * (W + 1) for i in x_bounds)
    y0, y1 = y_bounds
    add, sub = count.expand_as(x0), (-count).expand_as(x0)
    delta.scatter_add_(1, x0 + y0, add)
    delta.scatter_add_(1, x1 + y1, add)
    delta.scatter_add_(1, x0 + y1, sub)
    delta.scatter_add_(1, x1 + y0, sub)


@torch.no_grad()
def wheel_field_labels(poses, task):
    """Return [N, 2, H, W] float32 collision targets (RL, RR) for [px, py, hx, hy].

    A terrain sample at height z intersects a horizontal cylinder up to
    sqrt(r² - max(axle_z - z, 0)²) along the heading. Project each raised
    heightmap cell as a square and conservatively bound it in heading axes.
    Rasterizing these intervals costs O(raised samples + H*W) per pose.
    """
    out = poses.new_zeros((len(poses), 2, H, W), dtype=torch.float32)
    if not len(poses):
        return out
    hm = task.hm
    # A resident rollout can replace the layout in place. Compact once per
    # labelling call, before chunking, so neither heights nor positions go stale.
    i, j = (hm.h > 0).nonzero(as_tuple=True)
    if not len(i):
        return out
    wx, wy = hm.ox + i.float() * hm.res, hm.oy + j.float() * hm.res
    gap2 = (TIRE_RADIUS - hm.h[i, j].float()).clamp_min_(0).square_()
    tire = ((TIRE_RADIUS + PAD)**2 - gap2).sqrt()
    hub2 = (HUB_RADIUS + PAD)**2 - gap2
    hub = hub2.clamp_min(0).sqrt()
    tire_count = torch.ones_like(i, dtype=torch.int32)
    hub_count = (hub2 >= 0).int()  # Toys below the housing do not block even its centre.

    x0, y0 = grid_centres(poses.device)[0, 0]
    chunk = min(QUERY_CHUNK, max(1, _PAIR_LIMIT // len(i)))
    for start in range(0, len(poses), chunk):
        sl = slice(start, start + chunk)
        p = poses[sl].float()
        c, s = F.normalize(p[:, 2:4], dim=-1)[:, :, None].unbind(1)
        dx, dy = wx - p[:, :1], wy - p[:, 1:2]
        x = (c * dx + s * dy - x0) / RES
        y = (c * dy - s * dx - y0) / RES
        half = (c.abs() + s.abs()) * (.5 * hm.res)

        # Extra row and column absorb exclusive stops at the crop boundary.
        delta = torch.zeros((len(p), 3, (H + 1) * (W + 1)), dtype=torch.int32, device=p.device)
        _stamp(delta[:, 0], _bounds(x, (tire + half) / RES, H),
               _bounds(y, (TIRE_HALF_WIDTH + PAD + half) / RES, W), tire_count)
        hub_x = _bounds(x, (hub + half) / RES, H)
        hub_width = (HUB_HALF_WIDTH + PAD + half) / RES
        # Invert the housing offset to obtain *wheel* centres. RL's housing
        # is at negative local Y, so its obstructed wheel centres lie at +Y.
        for side, offset in enumerate((HUB_OFFSET, -HUB_OFFSET), start=1):
            _stamp(delta[:, side], hub_x, _bounds(y + offset / RES, hub_width, W), hub_count)
        assembly = delta[:, 1:].add_(delta[:, :1]).view(len(p), 2, H + 1, W + 1)
        hits = assembly.cumsum(2, dtype=torch.int32).cumsum(3, dtype=torch.int32)
        out[sl] = hits[:, :, :H, :W] > 0
    return out
