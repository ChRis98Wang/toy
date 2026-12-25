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

VERSION = "toy_field_32x24_v1"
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


@torch.no_grad()
def insert_grid(grid, sensor, depth, gravity_history, window, age_s, ids):
    """Scatter dense ToF relief and support returns into [N, 4, H, W] on fresh frames."""
    if not len(ids):
        return grid
    full = len(ids) == len(grid)

    def fresh(x):
        return x if full else x.index_select(0, ids)

    age = fresh(age_s).float()
    usable = (age >= 0.0) & (age <= GRAVITY_TICKS * DT)
    safe = torch.where(usable, age, 0.0)
    tilt = _gravity_at_exposure(fresh(gravity_history), safe)
    x, y, relief, support, valid = sensor.dense_projection(fresh(depth), tilt)
    offset = exposure_offset(fresh(window), safe).float()
    dx, dy, yaw = offset.unbind(-1)
    c, s = yaw.cos()[:, None, None], yaw.sin()[:, None, None]
    x_cur = dx[:, None, None] + c * x - s * y
    y_cur = dy[:, None, None] + s * x + c * y

    ix = ((x_cur - X_MIN) / RES).floor().long()
    iy = ((y_cur - Y_MIN) / RES).floor().long()
    in_bounds = (
        usable[:, None, None]
        & valid
        & (ix >= 0)
        & (ix < H)
        & (iy >= 0)
        & (iy < W)
    )
    cell = (ix.clamp(0, H - 1) * W + iy.clamp(0, W - 1)).flatten(1)
    m = len(cell)
    in_flat = in_bounds.flatten(1)
    rel_flat = torch.where(in_flat, relief.flatten(1), 0.0)
    sup_flat = torch.where(in_flat, support.flatten(1), 0.0)
    obs_flat = in_flat.float()

    new_rel = rel_flat.new_zeros((m, CELLS))
    new_sup = sup_flat.new_zeros((m, CELLS))
    new_obs = obs_flat.new_zeros((m, CELLS))
    new_rel.scatter_reduce_(1, cell, rel_flat, reduce="amax", include_self=True)
    new_sup.scatter_reduce_(1, cell, sup_flat, reduce="amax", include_self=True)
    new_obs.scatter_reduce_(1, cell, obs_flat, reduce="amax", include_self=True)

    new_rel = new_rel.view(m, 1, H, W)
    new_sup = torch.where(new_rel > 0.0, 0.0, new_sup.view(m, 1, H, W))
    has_obs = new_obs.view(m, 1, H, W) > 0.5
    age_val = (safe / TTL).clamp(0.0, 1.0)[:, None, None, None].expand_as(new_rel)

    old = fresh(grid).float()
    updated = torch.cat(
        (
            torch.where(has_obs, new_rel, old[:, 0:1]),
            torch.where(has_obs, new_sup, old[:, 1:2]),
            torch.where(has_obs, age_val, old[:, 2:3]),
            torch.where(has_obs, 1.0, old[:, 3:4]),
        ),
        dim=1,
    ).to(grid.dtype)
    if full:
        return updated
    out = grid.clone()
    out.index_copy_(0, ids, updated)
    return out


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
        self.detach_memory = detach_memory
        self.state_size = STATE_SIZE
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

    @staticmethod
    def split_state(state):
        """Return (prob [N, H, W], grid [N, 4, H, W]) from packed slice [N, STATE_SIZE]."""
        prob, grid = state.split((FIELD_SIZE, GRID_SIZE), dim=-1)
        return prob.view(-1, H, W), grid.view(-1, GRID_CHANNELS, H, W)

    @staticmethod
    def pack_state(prob, grid):
        return torch.cat((prob.flatten(1), grid.flatten(1)), dim=-1)

    @torch.no_grad()
    def update_grid(self, grid, step, depth, gravity_history, window, age_s, ids):
        grid = advance_grid(grid, step, centres=self._centres)
        return insert_grid(grid, self.sensor, depth, gravity_history, window, age_s, ids)

    def forward(self, grid, memory):
        """Predict toy risk logits [..., H, W] from [..., 4, H, W] grid and [..., D] memory."""
        lead = grid.shape[:-3]
        g = grid.detach().float().reshape(-1, GRID_CHANNELS, H, W)
        mem = (memory.detach() if self.detach_memory else memory).float().reshape(-1, memory.shape[-1])
        h = F.elu(self.conv1(g))
        gamma, beta = self.film(mem).chunk(2, dim=-1)
        h = h * (1.0 + 0.1 * gamma.tanh())[..., None, None] + beta[..., None, None]
        h = F.elu(self.conv2(h))
        h = F.elu(self.conv3(h))
        logits = self.out(h).squeeze(1)
        return logits.reshape(*lead, H, W)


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
def pack_field_labels(pose, valid, fresh, task, frames):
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
    targets = pose.new_zeros((count * frames, H, W), dtype=torch.float16)
    if rows.numel():
        t_vals = field_labels_for_poses(frame_pose.flatten(0, 1)[rows], task)
        targets[rows] = t_vals.to(torch.float16)
    return (
        targets.view(count, frames, H, W).transpose(0, 1).contiguous(),
        frame_valid.T.contiguous(),
    )


def field_sums(logits, target, grid, valid_frames, frame_scale):
    """Masked soft BCE over observed cells on valid fresh frames.

    logits, target: [frames, count, H, W]
    grid: [frames, count, 4, H, W]
    valid_frames: [frames, count] bool
    """
    obs = (grid[:, :, 3] > 0.5) & valid_frames[..., None, None]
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
    p = p_flat[o_flat]
    y = y_flat[o_flat]
    n = int(p.numel())
    if not n:
        return {"observed_cells": 0}
    mean_y = float(y.mean().item())
    const_brier = float(((y - mean_y).square().mean()).item())
    report = {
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
