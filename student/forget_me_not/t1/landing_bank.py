"""Sensor-only, immutable 4 cm landing safety maps for K-Motion."""

import torch

from .foot_memory import TTL
from .gait import DT
from .risk_field import CELLS, H, RES, W, X_MIN, Y_MIN
from .sync_read import RECENT

PARALLEL_VERSION = "parallel_toy_sole_leg_v1"
SLOT = CELLS + 4  # encoded safety raster, current pose in source coordinates, slot age
READ_WIDTH = 4 * RECENT * 12
PARALLEL_SLOT = 5 * CELLS + 4  # shared sole, FL/FR/RL/RR limb, one shared pose and age
PARALLEL_READ_WIDTH = 4 * RECENT * 21


@torch.no_grad()
def update(history, step, probability, seen, ids, *, inplace=False):
    """Advance poses at 50 Hz and append one snapshot per *delivered* image.

    The risk field is already synchronized to the heading at delivery.
    Each plane stores 1 + P(no toy hit for this event). Zero is reserved
    for missing evidence, including a completely empty reset slot.
    """
    paired = history.size(-1) == PARALLEL_SLOT
    shape = (len(history), 5, H, W) if paired else (len(history), H, W)
    if probability.shape != shape or history.size(-1) not in (SLOT, PARALLEL_SLOT):
        raise ValueError("Landing bank and forecast planes disagree")
    out = history.detach() if inplace else history.detach().clone()
    pose = out[..., -4:]
    x, y, yaw, age = pose.float().unbind(-1)
    dx, dy, turn = step.float()[:, None].unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    pose.copy_(torch.stack((x + c * dx - s * dy, y + s * dx + c * dy, yaw + turn, age + DT), -1))
    if not len(ids):
        return out

    full = len(ids) == len(out)
    if not full:
        probability = probability.index_select(0, ids)
        seen = seen.index_select(0, ids)
    p = probability.float()
    if paired:
        seen = seen[:, None]
    known = (seen > .5) & (p >= 0.) & (p <= 1.)
    encoded = torch.where(known, 2. - p, 0.).flatten(1)
    fresh = torch.cat((encoded.to(out.dtype), out.new_zeros((len(ids), 4))), -1)
    previous = out if full else out.index_select(0, ids)
    shifted = torch.cat((previous[:, 1:], fresh[:, None]), 1)
    if full:
        out.copy_(shifted)
    else:
        out.index_copy_(0, ids, shifted)
    return out


def _cells(u, v):
    """Row and column in cell units. Clamping only protects gather addresses."""
    inside = (u >= 0.) & (u < H) & (v >= 0.) & (v < W)
    idx = (u.floor().long() * W + v.floor().long()).clamp(0, CELLS - 1)
    return idx, inside


@torch.no_grad()
def read(history, centres, current_seen):
    """Return FP16 [B,4,8,12 or 21] flattened, with oldest-to-newest slots.

    Each patch uses the CURRENT heading so front/left keep their meaning
    through turns. Points are row-major (forward x, left y), centre at 4.
    The last three values encode target minus source cell centre (in cells)
    and seconds since delivery. Missing points are -1. Entirely missing
    tokens have all entries set to -1, even after long occlusions.
    """
    # Build just 36 points in the current crop, no full-map resampling.
    delta = torch.arange(-1, 2, device=history.device, dtype=torch.float32) * RES
    gx, gy = centres.float()[..., None, None, :].unbind(-1)
    gx, gy = gx + delta[:, None], gy + delta
    now, inside = _cells((gx - X_MIN) / RES, (gy - Y_MIN) / RES)
    live = current_seen.flatten(1).gather(1, now.flatten(1)).view_as(now)
    visible = inside & (live > .5)

    # Map each query directly into the original raster exactly once.
    x, y, yaw, age = history[..., -4:].float().unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    x, y, c, s = (value[..., None, None, None] for value in (x, y, c, s))
    u = (x + c * gx[:, None] - s * gy[:, None] - X_MIN) / RES
    v = (y + s * gx[:, None] + c * gy[:, None] - Y_MIN) / RES
    source, inside = _cells(u, v)
    fresh = (age >= 0.) & (age < TTL - 1.e-5)
    observable = (visible[:, None] & inside & fresh[..., None, None, None]).flatten(-2)
    address = source.flatten(-2)
    if history.size(-1) == PARALLEL_SLOT:
        # Share the exact pose, visibility and row-major 3x3 gather addresses.
        # Each leg sees the common sole plane and only its own limb prediction.
        offset = torch.arange(1, 5, device=history.device)[:, None] * CELLS
        address = torch.cat((address, address + offset), -1)
        observable = torch.cat((observable, observable), -1)
    encoded = history[..., :-4].gather(2, address.flatten(2)).view_as(address).float()
    valid = observable & (encoded >= 1.) & (encoded <= 2.)
    safety = torch.where(valid, encoded - 1., -1.)
    ux, vy = u[..., 1, 1], v[..., 1, 1]
    metadata = torch.stack((ux - ux.floor() - .5, vy - vy.floor() - .5,
                            age[..., None].expand_as(ux)), -1)
    meta = torch.where(valid.any(-1, keepdim=True), metadata, -1.)
    tokens = torch.cat((safety, meta), -1).transpose(1, 2)
    return tokens.to(torch.float16).flatten(1)
