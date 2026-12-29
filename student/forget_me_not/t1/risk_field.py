"""Local 2D continuous toy risk probability field in the robot heading frame.

Pure sensor-only inference (V25 ToF dense projection + IMU gravity + detached
student odometry + FMN memory). Ground-truth EDT margins enter only offline
during rollout labelling and evaluation.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .foot_memory import GRAVITY_TICKS, TTL, _gravity_at_exposure
from .footprint_tof import ToFFootprints
from .gait import DT
from .sync_read import exposure_offset

LEGACY_VERSION = "toy_field_32x24_v1"
VERSION = "toy_field_32x24_v2"
MAP_VERSIONS = {"legacy": LEGACY_VERSION, "anchored": VERSION}
MODES = ("observe", "future")

X_MIN, X_MAX = -0.36, 0.92
Y_MIN, Y_MAX = -0.48, 0.48
X_SPAN = X_MAX - X_MIN  # 1.28 m
Y_SPAN = Y_MAX - Y_MIN  # 0.96 m
RES = 0.04
H, W = 32, 24
CELLS = H * W
GRID_CHANNELS = 4
GRID_SIZE = GRID_CHANNELS * CELLS  # 3072
FIELD_SIZE = CELLS  # 768 (predicted toy probability telemetry)
STATE_SIZE = FIELD_SIZE + GRID_SIZE  # 3840

R0 = 0.015
SIGMA_R = 0.035
FIELD_WEIGHT = 0.02
FEATURE_DIM = 12  # 4 legs x (p, grad_x, grad_y)
QUERY_CHUNK = 2048


def grid_centres(device, dtype=torch.float32):
    """Cell centres [H, W, 2] as (x_forward, y_left) in heading frame."""
    xs = X_MIN + (torch.arange(H, device=device, dtype=dtype) + 0.5) * RES
    ys = Y_MIN + (torch.arange(W, device=device, dtype=dtype) + 0.5) * RES
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    return torch.stack((gx, gy), -1)


def xy_to_norm(xy):
    """Map heading-frame (x, y) to grid_sample (u_W, v_H) with align_corners=False."""
    x, y = xy.unbind(-1)
    u = ((y - Y_MIN) / Y_SPAN) * 2.0 - 1.0
    v = ((x - X_MIN) / X_SPAN) * 2.0 - 1.0
    return torch.stack((u, v), -1)


@torch.no_grad()
def advance_grid(grid, step, centres=None):
    """SE(2) inverse-motion warp of [N, 4, H, W] evidence grid at 50 Hz.

    Channels: [0: relief_norm, 1: support_conf, 2: age_norm, 3: observed_mask].
    """
    n = len(grid)
    if centres is None:
        centres = grid_centres(grid.device, torch.float32)
    dx, dy, yaw = step.float().unbind(-1)
    c, s = yaw.cos()[:, None, None], yaw.sin()[:, None, None]
    x_new = centres[..., 0][None]
    y_new = centres[..., 1][None]
    # Inverse of FootMemory._advance: (x_new, y_new) -> (x_old, y_old)
    x_old = dx[:, None, None] + c * x_new - s * y_new
    y_old = dy[:, None, None] + s * x_new + c * y_new
    sample = xy_to_norm(torch.stack((x_old, y_old), -1))
    warped = F.grid_sample(
        grid.float(), sample, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    obs = warped[:, 3:4] > 0.5
    age = warped[:, 2:3] + (DT / TTL)
    alive = obs & (age < 1.0 - 1e-5)
    relief = torch.where(alive, warped[:, 0:1].clamp(0.0, 1.0), 0.0)
    support = torch.where(alive, warped[:, 1:2].clamp(0.0, 1.0), 0.0)
    age = torch.where(alive, age.clamp(0.0, 1.0), 1.0)
    mask = alive.float()
    return torch.cat((relief, support, age, mask), dim=1).to(grid.dtype)


def _fresh_rows(x, ids):
    return x if len(ids) == len(x) else x.index_select(0, ids)


def _returns(sensor, depth, gravity_history, window, age_s, ids, projection=None):
    """Align only newly arrived pixels with the current robot heading."""
    if projection is None:
        age = _fresh_rows(age_s, ids).float()
        usable = (age >= 0.0) & (age <= GRAVITY_TICKS * DT)
        safe = torch.where(usable, age, 0.0)
        tilt = _gravity_at_exposure(_fresh_rows(gravity_history, ids), safe)
        pixels = sensor.dense_projection(_fresh_rows(depth, ids), tilt)
        offset = exposure_offset(_fresh_rows(window, ids), safe)
    else:
        pixels, offset, usable, safe = projection
    x, y, relief, support, valid = pixels
    dx, dy, yaw = offset.float().unbind(-1)
    c, s = yaw.cos()[:, None, None], yaw.sin()[:, None, None]
    x_cur = dx[:, None, None] + c * x - s * y
    y_cur = dy[:, None, None] + s * x + c * y
    return x_cur, y_cur, relief, support, usable[:, None, None] & valid, safe


def _raster(ix, iy, relief, support, valid, h, w):
    """Strongest obstacle evidence wins over support in the same exposure."""
    valid = (valid & (ix >= 0) & (ix < h) & (iy >= 0) & (iy < w)).flatten(1)
    cell = (ix.clamp(0, h - 1) * w + iy.clamp(0, w - 1)).flatten(1)

    def maximum(data):
        values = torch.where(valid, data.flatten(1), 0.)
        result = values.new_zeros((len(cell), h * w))
        result.scatter_reduce_(1, cell, values, reduce="amax", include_self=True)
        return result.view(-1, 1, h, w)

    raised = maximum(relief)
    return raised, torch.where(raised > 0., 0., maximum(support)), maximum(valid.float()) > .5


@torch.no_grad()
def insert_grid(grid, sensor, depth, gravity_history, window, age_s, ids, *, projection=None):
    """Original exposure update for unmarked checkpoints and paired evaluation."""
    if not len(ids):
        return grid
    x, y, relief, support, valid, safe = _returns(sensor, depth, gravity_history, window, age_s, ids, projection)
    ix = ((x - X_MIN) / RES).floor().long()
    iy = ((y - Y_MIN) / RES).floor().long()
    raised, floor, seen = _raster(ix, iy, relief, support, valid, H, W)
    age = (safe / TTL).clamp(0., 1.)[:, None, None, None].expand_as(raised)
    new = torch.cat((raised, floor, age, seen.float()), 1)
    updated = torch.where(seen, new, _fresh_rows(grid, ids).float()).to(grid.dtype)
    return updated if len(ids) == len(grid) else grid.index_copy(0, ids, updated)


# An odometric lattice fixed to the initial heading encloses the rotating
# 32x24 crop (40 cells diagonal) plus one guard cell on each side. The
# origin follows the crop centre in integer cells. No global pose is used.
CENTRE_X = (X_MIN + X_MAX) * .5
SIDE = math.ceil(math.hypot(H, W)) + 2
HALF = SIDE * RES * .5
ANCHOR_SIZE = 2 * SIDE * SIDE + 3  # signed evidence, remaining lifetime, SE(2)


def _anchor_uv():
    t = (torch.arange(SIDE, dtype=torch.float32) + .5) * (2. / SIDE) - 1.
    v, u = torch.meshgrid(t, t, indexing="ij")
    return torch.stack((u, v), -1)


def _move_anchor(pose, step):
    """Compose incoming body displacement in the OLD heading, then recenter."""
    x, y, heading = pose.unbind(-1)
    dx, dy, turn = step.float().unbind(-1)
    angle = heading + turn
    # The middle of the forward-biased viewport moves during pure yaw too.
    c, s = heading.cos(), heading.sin()
    tx = x + c * (dx - CENTRE_X) - s * dy + angle.cos() * CENTRE_X
    ty = y + s * (dx - CENTRE_X) + c * dy + angle.sin() * CENTRE_X
    centre = torch.stack((tx, ty), -1)
    shift = torch.round(centre / RES)
    return torch.cat((centre - shift * RES, angle[:, None]), -1), shift


def _to_anchor(x, y, pose):
    """Current heading-frame metres -> lattice metres about its centre."""
    dx, dy, yaw = pose[:, :, None, None].unbind(1)
    c, s = yaw.cos(), yaw.sin()
    x = x - CENTRE_X
    return dx + c*x - s*y, dy + s*x + c*y


def _render_anchor(reference, pose, centres):
    """Sample the reference once. Unknown pixels do not supply height or age."""
    x, y = _to_anchor(centres[..., 0], centres[..., 1], pose)
    query = torch.stack((y, x), -1) / HALF
    # Support and relief are exclusive in one source cell. Split their signs
    # before interpolation so adjacent floor cannot cancel a small obstacle.
    evidence, life = reference.split(1, 1)
    planes = torch.cat((evidence.clamp_min(0.), (-evidence).clamp_min(0.), life, (life > 0.).float()), 1)
    weighted = F.grid_sample(planes, query, mode="bilinear", align_corners=False)
    mass = weighted[:, 3:4]
    # At a half-cell shift in both axes an isolated return has 1/4 weight.
    # Do not extend evidence of free floor into poorly observed space.
    relief, support, life = (weighted[:, :3] / mass.clamp_min(.25)).clamp(0., 1.).split(1, 1)
    # A one-ULP misalignment can otherwise veto an adjacent flat cell.
    relief = relief.masked_fill(relief <= 1e-5, 0.)
    seen = (mass >= .5 - 1e-5) | ((mass >= .25 - 1e-5) & (relief > 0.))
    return torch.cat((torch.where(seen, relief, 0.),
                      torch.where(seen & (relief == 0.), support, 0.),
                      torch.where(seen, 1. - life, 1.), seen.float()), 1)


@torch.no_grad()
def anchored_grid(history, step, sensor, depth, gravity_history, window, age_s, ids, centres, uv,
                  *, projection=None):
    """Advance fixed evidence, then render a disposable CNN input at 50 Hz."""
    old = history[:, :-3].reshape(-1, 2, SIDE, SIDE).float()
    pose, shift = _move_anchor(history[:, -3:].float(), step)
    # Only integer copies, with zero fill (no wrap-around on large steps).
    source = uv + shift.flip(-1)[:, None, None] * (2. / SIDE)
    reference = F.grid_sample(old, source, mode="nearest", align_corners=False)
    life = reference[:, 1:2]
    if torch.jit.is_tracing():
        # ONNX has no shared-storage slices. Write the aged plane back explicitly.
        life = life - DT / TTL
        reference = torch.cat((reference[:, :1], life), 1)
    else:
        life.sub_(DT / TTL)
    reference.masked_fill_(life <= 1e-5, 0.)
    if len(ids):
        x, y, relief, support, valid, age = _returns(sensor, depth, gravity_history, window, age_s, ids, projection)
        # Keep the original sensor extent even when the backing array is larger.
        valid = valid & (x >= X_MIN) & (x < X_MAX) & (y >= Y_MIN) & (y < Y_MAX)
        ax, ay = _to_anchor(x, y, _fresh_rows(pose, ids))
        ix = ((ax + HALF) / RES).floor().long()
        iy = ((ay + HALF) / RES).floor().long()
        raised, floor, seen = _raster(ix, iy, relief, support, valid, SIDE, SIDE)
        prev = _fresh_rows(reference, ids)
        ttl = (1. - age / TTL)[:, None, None, None].expand_as(raised)
        replace = seen & (ttl >= prev[:, 1:2])
        updated = torch.where(replace, torch.cat((raised - floor, ttl), 1), prev)
        if len(ids) == len(reference):
            reference = updated
        else:
            reference.index_copy_(0, ids, updated)
    view = _render_anchor(reference, pose, centres)
    return view, torch.cat((reference.flatten(1), pose), 1)


def dilate_foot_wheel(prob):
    """Zero-parameter morphological dilation of toy probability field [..., H, W].

    Front foot: 3x3 disk-like max pool (+/-4 cm).
    Rear wheel: 5x3 X-aligned box max pool (+/-8 cm along X, +/-4 cm along Y).
    """
    lead = prob.shape[:-2]
    p4 = prob.reshape(-1, 1, H, W).float()
    front = F.max_pool2d(p4, kernel_size=3, stride=1, padding=1)
    rear = F.max_pool2d(p4, kernel_size=(5, 3), stride=1, padding=(2, 1))
    return front.reshape(*lead, H, W), rear.reshape(*lead, H, W)


@torch.no_grad()
def relief_features(relief, centres, observed):
    """Match supervision's containing cell. Unknown = (-1, 0, 0), never free.

    Estimate a slope only when both neighbours and the centre are visible.
    This geometric signal contains no probability predictions.
    """
    offsets = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
    x, y = centres.float().unbind(-1)
    i = ((x - X_MIN) / RES).floor().long()
    j = ((y - Y_MIN) / RES).floor().long()
    # Read just five cells around each leg. No padding or border extrapolation.
    ii = torch.stack([i + di for di, _ in offsets], -1)
    jj = torch.stack([j + dj for _, dj in offsets], -1)
    inside = (ii >= 0) & (ii < H) & (jj >= 0) & (jj < W)
    idx = (ii * W + jj).clamp(0, CELLS - 1).flatten(-2)
    values = relief.flatten(-2).gather(-1, idx).view_as(ii).float()
    seen = observed.flatten(-2).gather(-1, idx).view_as(ii)
    known = inside & (seen > .5) & torch.isfinite(values)
    p = torch.where(known[..., 0], values[..., 0], -1.)

    def slope(a, b):
        valid = known[..., 0] & known[..., a] & known[..., b]
        return torch.where(valid, .5 * (values[..., a] - values[..., b]), 0.)

    return torch.stack((p, slope(1, 2), slope(3, 4)), -1).flatten(-2)


def sample_leg_features(prob, centres):
    """Sample detached (p, grad_x, grad_y) at four heading-frame leg centres.

    prob: [..., H, W] toy probability field (detached inside).
    centres: [..., 4, 2] (FL, FR, RL, RR) in heading frame metres.
    Returns [..., 12] in [p, gx, gy] order per leg.
    """
    prob = prob.detach().float()
    lead = prob.shape[:-2]
    front, rear = dilate_foot_wheel(prob)

    def _pack_with_grad(field):
        f4 = field.reshape(-1, 1, H, W)
        padded = F.pad(f4, (1, 1, 1, 1), mode="replicate")
        # Central finite difference scaled by RES so values stay O(1).
        gx = 0.5 * (padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1])
        gy = 0.5 * (padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2])
        return torch.cat((f4, gx, gy), dim=1)  # [B, 3, H, W]

    f_pack = _pack_with_grad(front)
    r_pack = _pack_with_grad(rear)
    c_flat = centres.detach().float().reshape(-1, 4, 2)
    grid_front = xy_to_norm(c_flat[:, :2])[:, None, :, :]  # [B, 1, 2, 2]
    grid_rear = xy_to_norm(c_flat[:, 2:])[:, None, :, :]  # [B, 1, 2, 2]
    feat_front = F.grid_sample(
        f_pack, grid_front, mode="bilinear", padding_mode="border", align_corners=False
    ).squeeze(2).transpose(1, 2)  # [B, 2, 3]
    feat_rear = F.grid_sample(
        r_pack, grid_rear, mode="bilinear", padding_mode="border", align_corners=False
    ).squeeze(2).transpose(1, 2)  # [B, 2, 3]
    return torch.cat((feat_front, feat_rear), dim=1).reshape(*lead, FEATURE_DIM)


class RiskFieldHead(nn.Module):
    """Lightweight 2D Conv + FiLM head predicting [..., H, W] toy risk logits."""

    def __init__(self, memory_dim, *, control_mode="observe", detach_memory=False):
        super().__init__()
        if control_mode not in MODES:
            raise ValueError(f"Expected risk_field control_mode in {MODES}")
        self.control_mode = control_mode
        self.sweep = None
        self.sole = False
        self.detach_memory = detach_memory
        self.map_mode = "anchored"
        self.register_buffer("_uv", _anchor_uv(), persistent=False)
        self.sensor = ToFFootprints()
        self.register_buffer("_centres", grid_centres(torch.device("cpu")), persistent=False)
        self.conv1 = nn.Conv2d(GRID_CHANNELS, 32, kernel_size=3, padding=1)
        self.film = nn.Linear(memory_dim, 64)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=2, dilation=2)
        self.conv3 = nn.Conv2d(32, 16, kernel_size=3, padding=1)
        self.out = nn.Conv2d(16, 1, kernel_size=1)
        with torch.no_grad():
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
            nn.init.constant_(self.out.bias, -2.5)

    @torch.no_grad()
    def enable_wheel_risk(self):
        """Share one trunk. Each rear channel predicts its whole assembly."""
        self._extend_field(3)

    @property
    def parallel_footholds(self):
        return self.out.out_channels in (4, 5)

    @property
    def path_footholds(self):
        return self.out.out_channels == 4

    @property
    def trajectory_footholds(self):
        return getattr(getattr(self, "paths", None), "trajectory", False)

    @torch.no_grad()
    def enable_parallel_footholds(self, version=None, *, restore=False):
        """V1 is retained for old checkpoints. V2 stores only fine sole evidence."""
        from .landing_bank import PARALLEL_VERSION, PATH_VERSION, TRAJECTORY_VERSION
        if version not in (None, PARALLEL_VERSION, PATH_VERSION, TRAJECTORY_VERSION):
            raise ValueError("Unknown parallel foothold version")
        if not self.sole or self.control_mode != "future":
            raise ValueError("Parallel footholds require the landing safety head")
        # Preserve the backbone's initialization across paired experiments.
        with torch.random.fork_rng(devices=[]):
            if version in (PATH_VERSION, TRAJECTORY_VERSION):
                from .path_risk import PathRisk
                self._extend_field(4)
                self.paths = PathRisk(restore=restore, trajectory=version == TRAJECTORY_VERSION)
                self.paths.to(self.out.weight).train(self.training)
            else:
                self._extend_field(5)
        self.detach_memory = True

    def _extend_field(self, channels):
        old = self.out
        if old.out_channels != 1:
            raise ValueError("Unexpected risk field output width")
        out = nn.Conv2d(old.in_channels, channels, kernel_size=1).to(old.weight)
        out.weight[:1].copy_(old.weight)
        out.bias[:1].copy_(old.bias)
        nn.init.constant_(out.bias[1:], -2.5)
        self.out = out.train(old.training)

    @property
    def state_size(self):
        if self.map_mode not in MAP_VERSIONS:
            raise ValueError("Unknown risk map propagation mode")
        return STATE_SIZE + (ANCHOR_SIZE if self.map_mode == "anchored" else 0)

    @staticmethod
    def split_state(state):
        """Return (prob [N, H, W], grid [N, 4, H, W]) from the telemetry prefix."""
        prob, grid = state[:, :STATE_SIZE].split((FIELD_SIZE, GRID_SIZE), dim=-1)
        return prob.view(-1, H, W), grid.view(-1, GRID_CHANNELS, H, W)

    @staticmethod
    def pack_state(prob, grid, history, out=None):
        # Sampling owns a strided slice in the recurrent state. Avoid
        # materialising a full temporary before copying it back every tick.
        if out is not None:
            out[:, :FIELD_SIZE].copy_(prob.flatten(1))
            out[:, FIELD_SIZE:STATE_SIZE].copy_(grid.flatten(1))
            if history.shape[1]:
                out[:, STATE_SIZE:].copy_(history)
            return out
        return torch.cat((prob.flatten(1), grid.flatten(1), history), dim=-1)

    @torch.no_grad()
    def update_grid(self, state, step, depth, gravity_history, window, age_s, ids, *, projection=None):
        history = state[:, STATE_SIZE:]
        if self.map_mode == "anchored":
            return anchored_grid(history, step, self.sensor, depth, gravity_history, window,
                                 age_s, ids, self._centres, self._uv, projection=projection)
        _, grid = self.split_state(state)
        grid = advance_grid(grid, step, centres=self._centres)
        return insert_grid(grid, self.sensor, depth, gravity_history, window, age_s, ids,
                           projection=projection), history

    @torch.no_grad()
    def predict_delivered(self, state, grid, memory, ids):
        """V2 only. The bank consumes one fine raster per new image, never per motor tick."""
        previous, _ = self.split_state(state)
        if not len(ids):
            return grid.new_empty(0, 2 * H, 2 * W), previous.clone()
        full = len(grid) == len(ids)
        if not full:
            grid, memory = grid.index_select(0, ids), memory.index_select(0, ids)
        p = self(grid, memory).float().sigmoid()
        # The coarse prefix is for legacy telemetry only. Keep the last delivered value.
        pooled = F.avg_pool2d(p[:, None], 2).squeeze(1).to(previous)
        return p, pooled if full else previous.index_copy(0, ids, pooled)

    def forward(self, grid, memory):
        """Return [..., H, W] or [..., C, H, W] for wheel and parallel foothold studies."""
        lead = grid.shape[:-3]
        g = grid.detach().float().reshape(-1, GRID_CHANNELS, H, W)
        mem = (memory.detach() if self.detach_memory else memory).float().reshape(-1, memory.shape[-1])
        h = F.elu(self.conv1(g))
        gamma, beta = self.film(mem).chunk(2, dim=-1)
        h = h * (1.0 + 0.1 * gamma.tanh())[..., None, None] + beta[..., None, None]
        h = F.elu(self.conv2(h))
        h = F.elu(self.conv3(h))
        logits = self.out(h)
        if self.path_footholds:
            # One logit per 2 cm subcell. Do not interpolate a coarse probability.
            return F.pixel_shuffle(logits, 2).reshape(*lead, 2 * H, 2 * W)
        if self.out.out_channels == 1:
            return logits.reshape(*lead, H, W)
        return logits.reshape(*lead, self.out.out_channels, H, W)


def _query_margin(hm, xy):
    """Bilinear lookup on hm.toy_margin at world xy (..., 2)."""
    margin = hm.toy_margin
    u = ((xy[..., 0] - hm.ox) / hm.res).clamp(0.0, hm.nx - 1.001)
    v = ((xy[..., 1] - hm.oy) / hm.res).clamp(0.0, hm.ny - 1.001)
    i0, j0 = u.floor().long(), v.floor().long()
    fu, fv = u - i0, v - j0
    m00, m10 = margin[i0, j0], margin[i0 + 1, j0]
    m01, m11 = margin[i0, j0 + 1], margin[i0 + 1, j0 + 1]
    return (m00 * (1.0 - fu) + m10 * fu) * (1.0 - fv) + (m01 * (1.0 - fu) + m11 * fu) * fv


def margin_to_risk(distance):
    """Smooth Gaussian risk decay outside toy boundary."""
    excess = (distance - R0).clamp_min(0.0)
    return torch.exp(-0.5 * (excess / SIGMA_R).square())


@torch.no_grad()
def field_labels_for_poses(poses, task):
    """Compute [M, H, W] smooth toy risk targets from [M, 4] (px, py, hx, hy) world poses."""
    m = len(poses)
    dev = poses.device
    centres = grid_centres(dev, torch.float32)  # [H, W, 2]
    hm = task.hm
    if not hasattr(hm, "toy_margin"):
        raise ValueError("HeightMap is missing toy_margin; update t1/course.py:fields()")
    out = poses.new_zeros((m, H, W), dtype=torch.float32)
    for start in range(0, m, QUERY_CHUNK):
        sl = slice(start, start + QUERY_CHUNK)
        p, heading = poses[sl, :2], F.normalize(poses[sl, 2:4], dim=-1)
        c, s = heading.unbind(-1)
        # heading-frame (x, y) -> world (x_w, y_w)
        gx, gy = centres[..., 0][None], centres[..., 1][None]
        wx = p[:, 0, None, None] + c[:, None, None] * gx - s[:, None, None] * gy
        wy = p[:, 1, None, None] + s[:, None, None] * gx + c[:, None, None] * gy
        d = _query_margin(hm, torch.stack((wx, wy), -1))
        out[sl] = margin_to_risk(d)
    return out


@torch.no_grad()
def pack_field_labels(pose, valid, fresh, task, frames, *, wheel_risk=False):
    """Pack [frames, N, H, W] FP16 ground-truth risk fields aligned with DepthFrames."""
    steps, count = fresh.shape
    dev = fresh.device
    times = torch.arange(steps, device=dev)[:, None]
    ordered = torch.where(fresh, times, steps).T.sort(1).values[:, :frames]  # [N, frames]
    has_frame = ordered < steps
    frame_t = ordered.clamp_max(steps - 1)
    b = torch.arange(count, device=dev)[:, None]
    frame_valid = has_frame & valid[frame_t, b]  # [N, frames]
    frame_pose = pose[frame_t, b, :4]  # [N, frames, 4]

    flat_valid = frame_valid.flatten()
    rows = flat_valid.nonzero().flatten()
    shape = (3, H, W) if wheel_risk else (H, W)
    targets = pose.new_zeros((count * frames, *shape), dtype=torch.float16)
    if rows.numel():
        queries = frame_pose.flatten(0, 1)[rows]
        generic = field_labels_for_poses(queries, task).half()
        if wheel_risk:
            from .wheel_field import wheel_field_labels
            targets[rows, 0] = generic
            targets[rows, 1:] = wheel_field_labels(queries, task).half()
        else:
            targets[rows] = generic
    return (
        targets.view(count, frames, *shape).transpose(0, 1).contiguous(),
        frame_valid.T.contiguous(),
    )


def field_sums(logits, target, grid, valid_frames, frame_scale):
    """Masked soft BCE over observed cells on valid fresh frames.

    logits, target: [frames, count, H, W]
    grid: [frames, count, 4, H, W]
    valid_frames: [frames, count] bool
    """
    obs = (grid[:, :, 3] > 0.5) & valid_frames[..., None, None]
    if logits.ndim == 5:
        if logits.shape != target.shape or logits.shape[2] != 3:
            raise ValueError("Expected generic, left and right assembly targets")
        base, metrics = field_sums(logits[:, :, 0], target[:, :, 0], grid, valid_frames, frame_scale)
        # One unweighted Bernoulli target per wheel centre. Do not duplicate
        # positive supervision when both parts hit or change generic loss.
        mask = obs.unsqueeze(2)
        z = torch.where(mask, logits[:, :, 1:].float(), 0.)
        y = torch.where(mask, target[:, :, 1:].float(), 0.)
        n = (2 * obs.sum((-2, -1))).clamp_min(1)
        def reduce(values):
            per_frame = (values * mask).sum((-3, -2, -1)) / n
            return per_frame.sum() * frame_scale
        wheel = reduce(F.binary_cross_entropy_with_logits(z, y, reduction="none"))
        metrics["wheel_field_loss"] = wheel.detach()
        metrics["wheel_field_brier"] = reduce((z.detach().sigmoid() - y).square())
        return base + wheel, metrics
    safe_logits = torch.where(obs, logits.float(), 0.0)
    y = torch.where(obs, target.float(), 0.0)
    bce = F.binary_cross_entropy_with_logits(safe_logits, y, reduction="none")
    weight = torch.where(obs, 1.0 + 3.0 * (y > 0.05).float(), 0.0)
    w_sum = weight.sum((-2, -1)).clamp_min(1.0)
    per_frame = (bce * weight).sum((-2, -1)) / w_sum
    has_obs = obs.any(dim=(-2, -1))
    loss = torch.where(has_obs, per_frame, 0.0).sum() * frame_scale
    with torch.no_grad():
        p = safe_logits.sigmoid()
        obs_count = obs.float().sum((-2, -1)).clamp_min(1.0)
        brier = (torch.where(obs, (p - y).square(), 0.0).sum((-2, -1)) / obs_count)
        brier_sum = torch.where(has_obs, brier, 0.0).sum() * frame_scale
        metrics = {
            "risk_field_loss": loss.detach(),
            "risk_field_brier": brier_sum,
        }
        # Band diagnostics: near (y > 0.7), mid (0.15 < y <= 0.7), far (y <= 0.15)
        bands = (
            ("near", obs & (y > 0.7)),
            ("mid", obs & (y > 0.15) & (y <= 0.7)),
            ("far", obs & (y <= 0.15)),
        )
        for name, bmask in bands:
            bcnt = bmask.float().sum((-2, -1))
            active = bcnt > 0
            denom = bcnt.clamp_min(1.0)
            pred_mean = torch.where(active, torch.where(bmask, p, 0.0).sum((-2, -1)) / denom, 0.0)
            true_mean = torch.where(active, torch.where(bmask, y, 0.0).sum((-2, -1)) / denom, 0.0)
            metrics[f"risk_field_{name}_pred"] = pred_mean.sum() * frame_scale
            metrics[f"risk_field_{name}_actual"] = true_mean.sum() * frame_scale
    return loss, metrics


@torch.no_grad()
def field_report(probs, obs_masks, poses, valid, task):
    """Evaluate spatial probability field calibration on valid observed cells.

    probs, obs_masks: [K, N, H, W]; poses: [K, N, 4]; valid: [K, N] bool.
    """
    mask = valid.flatten()
    rows = mask.nonzero().flatten()
    if not rows.numel():
        return {"observed_cells": 0}
    p_flat = probs.flatten(0, 1)[rows].float()
    o_flat = (obs_masks.flatten(0, 1)[rows] > 0.5)
    y_flat = field_labels_for_poses(poses.flatten(0, 1)[rows], task)
    # Evaluate the same rear half-plane even if a propagator loses all
    # evidence. Unknown cells use the scorer's neutral pre-dilation prior.
    rear = slice(0, round(-X_MIN / RES))
    seen = o_flat[:, rear]
    target = y_flat[:, rear]
    prior = torch.where(seen, p_flat[:, rear], .5)
    near = target > .7
    rear_stats = dict(rear_cells=seen.numel(), rear_observed=int(seen.sum()),
                      rear_near_cells=int(near.sum()), rear_near_observed=int((near & seen).sum()),
                      rear_brier=float((prior - target).square().mean()))
    p = p_flat[o_flat]
    y = y_flat[o_flat]
    n = int(p.numel())
    if not n:
        return {"observed_cells": 0, **rear_stats}
    mean_y = float(y.mean().item())
    const_brier = float(((y - mean_y).square().mean()).item())
    report = {
        **rear_stats,
        "observed_cells": n,
        "predicted": float(p.mean().item()),
        "actual": mean_y,
        "brier": float(((p - y).square().mean()).item()),
        "constant_brier": const_brier,
        "mae": float((p - y).abs().mean().item()),
        "bands": {},
    }
    for name, bmask in (
        ("near_0_4cm", y > 0.7),
        ("mid_4_8cm", (y > 0.15) & (y <= 0.7)),
        ("far_gt_8cm", y <= 0.15),
    ):
        cnt = int(bmask.sum().item())
        if cnt:
            report["bands"][name] = {
                "cells": cnt,
                "predicted": float(p[bmask].mean().item()),
                "actual": float(y[bmask].mean().item()),
                "brier": float(((p[bmask] - y[bmask]).square().mean()).item()),
            }
    return report
