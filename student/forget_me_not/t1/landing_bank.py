"""Sensor-only landing memory. Each slot stays in its delivery frame."""

import torch

from .foot_memory import TTL
from .gait import DT
from .landing_geometry import POINTS, candidate_xy
from .risk_field import CELLS, H, RES, W, X_MIN, Y_MIN
from .sync_read import RECENT

PARALLEL_VERSION = "parallel_toy_sole_leg_v1"
SLOT = CELLS + 4  # encoded safety raster, current pose in source coordinates, slot age
READ_WIDTH = 4 * RECENT * 12
PARALLEL_SLOT = 5 * CELLS + 4  # shared sole, FL/FR/RL/RR limb, one shared pose and age
PARALLEL_READ_WIDTH = 4 * RECENT * 21
PATH_VERSION = "path_toy_sole_leg_v2"
TRAJECTORY_VERSION = "trajectory_toy_sole_leg_hard_v3"
FINE_H, FINE_W = 2 * H, 2 * W
PATH_SLOT = FINE_H * FINE_W + 4  # only static sole safety survives across ticks
PATCH_RADIUS = 2
PATH_READ_WIDTH = 4 * len(POINTS) * 8


def fine_seen(seen):
    """Four predictions share one 4 cm input evidence bit."""
    if seen.shape[-2:] == (H, W):
        if torch.jit.is_tracing():
            # Avoid the legacy ONNX repeat_interleave lowering mutating
            # shared negative dimension constants used by later operators.
            return seen[..., None, :, None].expand(-1, -1, 2, -1, 2).reshape(-1, FINE_H, FINE_W)
        return seen.repeat_interleave(2, -2).repeat_interleave(2, -1)
    if seen.shape[-2:] != (FINE_H, FINE_W):
        raise ValueError("Malformed landing visibility mask")
    return seen


@torch.no_grad()
def update(history, step, probability, seen, ids, *, inplace=False):
    """Advance poses at 50 Hz and append one snapshot per *delivered* image.

    The risk field is already synchronized to the heading at delivery.
    Each plane stores 1 + P(no toy hit for this event). Zero is reserved
    for missing evidence, including a completely empty reset slot.
    """
    paired = history.size(-1) == PARALLEL_SLOT
    fine = history.size(-1) == PATH_SLOT
    shape = (len(history), 5, H, W) if paired else (len(history), H, W)
    if fine:
        shape = (len(history), FINE_H, FINE_W)
    arrivals_only = fine and probability.shape == (len(ids), FINE_H, FINE_W)
    if (not arrivals_only and probability.shape != shape) or history.size(-1) not in (SLOT, PARALLEL_SLOT, PATH_SLOT):
        raise ValueError("Landing bank and forecast planes disagree")
    out = history.detach() if inplace else history.detach().clone()
    pose = out[..., -4:]
    x, y, yaw, age = pose.float().unbind(-1)
    dx, dy, turn = step.float()[:, None].unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    updated = torch.stack((x + c * dx - s * dy, y + s * dx + c * dy, yaw + turn, age + DT), -1)
    if torch.jit.is_tracing():
        out = torch.cat((out[..., :-4], updated.to(out.dtype)), -1)
    else:
        pose.copy_(updated)
    if not len(ids):
        return out

    full = len(ids) == len(out)
    if not full:
        if not arrivals_only:
            probability = probability.index_select(0, ids)
        seen = seen.index_select(0, ids)
    p = probability.float()
    if paired:
        seen = seen[:, None]
    if fine:
        seen = fine_seen(seen)
    known = (seen > .5) & (p >= 0.) & (p <= 1.)
    encoded = torch.where(known, 2. - p, 0.).flatten(1)
    fresh = torch.cat((encoded.to(out.dtype), out.new_zeros((len(ids), 4))), -1)
    previous = out if full else out.index_select(0, ids)
    shifted = torch.cat((previous[:, 1:], fresh[:, None]), 1)
    if full:
        if torch.jit.is_tracing():
            return shifted
        out.copy_(shifted)
    else:
        out.index_copy_(0, ids, shifted)
    return out


def _cells(u, v, height=H, width=W):
    """Row and column in cell units. Clamping only protects gather addresses."""
    inside = (u >= 0.) & (u < height) & (v >= 0.) & (v < width)
    idx = (u.floor().long() * width + v.floor().long()).clamp(0, height * width - 1)
    return idx, inside


def fine_cell(x, y):
    """Shared 20 mm addressing for real contact labels and sensor-only reads."""
    u, v = (x - X_MIN) / (.5 * RES), (y - Y_MIN) / (.5 * RES)
    index, inside = _cells(u, v, FINE_H, FINE_W)
    return index, inside, u, v


@torch.no_grad()
def read_candidates(history, centres, current_seen):
    """Read a 5x5 patch from the newest slot that observed each exact target.

    Preserve older evidence during occlusion. Return addresses for the last
    slot only, so an older observation never inflates fork-label coverage.
    """
    batch = len(history)
    if (history.shape != (batch, RECENT, PATH_SLOT) or centres.shape != (batch, 4, 2)
            or current_seen.shape != (batch, H, W)):
        raise ValueError("Expected a V2 safety bank and four heading-frame centres")
    gx, gy = candidate_xy(centres.float())[:, None].unbind(-1)
    x, y, yaw, age = history[..., None, None, -4:].float().unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    idx, inside, u, v = fine_cell(x + c * gx - s * gy, y + s * gx + c * gy)
    encoded = history[..., :-4].gather(2, idx.flatten(2)).view_as(idx).float()
    known = inside & (age >= 0.) & (age < TTL - 1.e-5) & (encoded >= 1.) & (encoded <= 2.)
    order = torch.arange(RECENT, device=history.device)[:, None, None]
    latest = torch.where(known, order, -1).amax(1)
    slot = latest.clamp_min(0)
    newest = latest == RECENT - 1

    def select(field):
        return field.gather(1, slot[:, None]).squeeze(1)

    # Gather only one patch per target. Check rows/columns independently so
    # an offset past a side boundary cannot wrap into the next row.
    u, v = select(u), select(v)
    delta = torch.arange(-PATCH_RADIUS, PATCH_RADIUS + 1, device=history.device)
    cell, inside = _cells(u.floor()[..., None, None] + delta[:, None], v.floor()[..., None, None] + delta,
                          FINE_H, FINE_W)
    cell = cell.flatten(-2)
    source = slot[..., None] * PATH_SLOT + cell
    patch = history.flatten(1).gather(1, source.flatten(1)).view_as(cell).float()
    valid = inside.flatten(-2) & (patch >= 1.) & (patch <= 2.)
    safety = patch - 1.
    count = valid.sum(-1)
    mean = safety.masked_fill(~valid, 0.).sum(-1) / count.clamp_min(1)
    minimum = safety.masked_fill(~valid, 1.).amin(-1)
    token = torch.stack((select(encoded) - 1., u - u.floor() - .5, v - v.floor() - .5,
                         select(age.expand_as(encoded)), mean, minimum, count / cell.size(-1),
                         newest.float()), -1).masked_fill(latest[..., None] < 0, -1.)
    addresses = idx[:, -1].masked_fill(~newest, -1)
    patches = cell.masked_fill(~(newest[..., None] & valid), -1)
    return token.to(torch.float16).flatten(1), addresses, patches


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
