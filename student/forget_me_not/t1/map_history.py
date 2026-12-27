"""K-Map-Concat stores immutable local risk rasters beside the visual keys."""
import torch
from torch.nn import functional as F

from . import risk_field
from .foot_memory import TTL
from .gait import DT
from .sync_read import RECENT

H, W = risk_field.H // 2, risk_field.W // 2
RES = 2 * risk_field.RES
X_MIN, Y_MIN = risk_field.X_MIN, risk_field.Y_MIN
MAP_WIDTH = 2 * H * W
WHEEL_MAP_WIDTH = 4 * H * W  # generic, left assembly, right assembly, common coverage
# A footprint is directional. At 0.2 rad a 10 cm lever arm moves by 2 cm
# (half a source cell). Never reuse it through an arbitrary heading change.
MAX_WHEEL_YAW = .2
SLOT_SIZE = MAP_WIDTH + 4  # current SE(2) relative to delivery, age in seconds
STATE_SIZE = RECENT * SLOT_SIZE


@torch.no_grad()
def update_history(history, step, probability, seen, ids, *, inplace=False):
    """Compose student odometry at 50 Hz. Only fresh lanes append a new raster.

    RiskFieldHead already places its outputs in the current heading. Tag the
    inserted map at identity, not at the earlier camera exposure pose.
    """
    out = history.detach() if inplace else history.detach().clone()
    pose = out[..., -4:]
    x, y, yaw, age = pose.unbind(-1)
    dx, dy, turn = step.float()[:, None].unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    pose.copy_(torch.stack((x + c*dx - s*dy, y + s*dx + c*dy, yaw + turn, age + DT), -1))
    if not len(ids):
        return out

    full = len(ids) == len(out)
    if not full:
        probability = probability.index_select(0, ids)
        seen = seen.index_select(0, ids)
    known = seen[:, None] > .5
    if probability.ndim == 3:
        probability = probability[:, None]
    risk = F.max_pool2d(probability.float().masked_fill(~known, 0.), 2)
    coverage = F.avg_pool2d(known.float(), 2)
    new = torch.cat((risk.flatten(1), coverage.flatten(1), out.new_zeros((len(ids), 4))), 1)
    previous = out if full else out.index_select(0, ids)
    shifted = torch.cat((previous[:, 1:], new[:, None].to(out.dtype)), 1)
    if full:
        out.copy_(shifted)
    else:
        out.index_copy_(0, ids, shifted)
    return out


@torch.no_grad()
def read_history(history, weights, centres=None, *, current_seen=None):
    """Warp once from each original delivery. Return [risks..., known fraction].

    The last channel distinguishes low risk on observed floor from no data.
    Bilinear interpolation and temporal fusion use premultiplied visibility to
    avoid attenuating a prediction just because an adjacent cell is unknown.
    """
    if centres is None:
        centres = risk_field.grid_centres(history.device)[::2, ::2] + .5 * risk_field.RES
    maps = history[..., :-4].view(len(history), RECENT, -1, H, W).float()
    risk, coverage = maps[:, :, :-1], maps[:, :, -1:]
    x, y, yaw, age = history[..., -4:].float().unbind(-1)
    live = age < TTL - 1e-5
    if maps.shape[2] > 2:
        live &= yaw.abs() <= MAX_WHEEL_YAW
    attention = weights.float().masked_fill(~live, 0.)
    attention = attention / attention.sum(1, keepdim=True).clamp_min(1e-8)

    # For every target cell in today's heading, find its source in each
    # delivery frame. Forward x is the row axis, lateral y the column axis.
    gx, gy = centres.float().unbind(-1)
    c, s = yaw.cos()[..., None, None], yaw.sin()[..., None, None]
    sx = x[..., None, None] + c*gx - s*gy
    sy = y[..., None, None] + s*gx + c*gy
    grid = torch.stack(((sy - Y_MIN) * (2. / risk_field.Y_SPAN) - 1.,
                        (sx - X_MIN) * (2. / risk_field.X_SPAN) - 1.), -1)
    planes = torch.cat((risk * coverage, coverage), 2)
    sampled = F.grid_sample(planes.flatten(0, 1), grid.flatten(0, 1),
                            mode="bilinear", padding_mode="zeros", align_corners=False)
    aligned = sampled.view_as(maps)
    fused = (attention[..., None, None, None] * aligned).sum(1)
    total, mass = fused[:, :-1], fused[:, -1:]
    # Suppress round-off at exact cell boundaries before normalizing.
    observed = mass > 1e-5
    if current_seen is not None:
        # A field snapshot may already contain old evidence on insertion.
        # Once the live grid expires an entire 8 cm tile, the FIFO cannot
        # extend its visibility for another snapshot lifetime.
        observed &= F.max_pool2d(current_seen.float()[:, None], 2) > .5
    score = torch.where(observed, total / mass.clamp_min(1e-5), 0.)
    result = torch.cat((score, torch.where(observed, mass, 0.)), 1)
    # Issue exactly the precision saved in PPO replay (one summary per tick).
    return result.flatten(1).to(torch.float16)
