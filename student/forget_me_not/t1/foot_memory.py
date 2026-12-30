"""Explicit, short-range support evidence in the robot's current heading frame.

The bank belongs to each controller's recurrent state, never to module globals.
Only policy ToF, projected gravity and detached FMN increments write to it.
"""
import math

import torch
from torch import nn

from .footprint_tof import ToFFootprints
from .gait import DT
from .rl_clock import HZ, SLOW
from .sync_read import HISTORY, exposure_offset

VERSION = "tof_support_v1"
POINTS = 16
FRAMES = 24
SLOTS = FRAMES * POINTS
TTL = 2.4
GRAVITY_TICKS = HISTORY + 1
BANK_SIZE = SLOTS * 4 + GRAVITY_TICKS * 3
READ_SIZE = 32 * 4
STATE_SIZE = READ_SIZE + BANK_SIZE
VETO_RADIUS = .055


@torch.no_grad()
def touchdown_centres(proprio, step, frequency):
    """Four heading-frame XY queries for one tick or a packed sequence.

    The clock lives in the last two proprioceptive channels. The step is
    the student's incoming SE(2) increment, never a simulator measurement.
    For all three PrecisionTrot gears the stride saturates at 190 mm.
    Nominal X is the neutral X (+/-180 mm) -55 mm + half that stride.
    """
    if frequency not in (HZ, 1.92, 2.56, 3.20):
        raise ValueError("Local ToF reads require a registered Trot frequency")
    if (proprio is None or step is None or proprio.shape[-1] != 44
            or step.shape != (*proprio.shape[:-1], 3)):
        raise ValueError("Expected aligned 44D proprioception and 3D odometer increments")
    sine, cosine = proprio[..., -2:].unbind(-1)
    phase = torch.atan2(sine, cosine) / math.tau
    # FL/RR and FR/RL form the two diagonal pairs. At lift-off allow the
    # complete 40% swing, then track the time remaining at the commanded tick.
    u = torch.stack((phase - .05, phase + .45), -1).remainder(1.)
    upcoming = (u + frequency * DT).remainder(1.)
    remaining = torch.where(upcoming < u, .40, (.40 - upcoming).clamp_min(0.))
    cap = SLOW["speed"] if frequency == HZ else frequency / 3.20
    speed = (step[..., 0] / DT).clamp(.5 * cap, cap)
    a, b = (remaining * (speed / frequency)[..., None]).unbind(-1)
    if frequency == HZ:
        # Native Trot does not saturate its stride at this pace.
        bias = -.055 + cap * SLOW["duty"] / frequency
        front, rear = .18 + bias, -.18 + bias
    else:
        front, rear = .220, -.140
    x = torch.stack((a + front, b + front, b + rear, a + rear), -1)
    y = torch.stack(tuple(torch.full_like(a, v) for v in
                          (.16615, -.16615, .134065, -.134365)), -1)
    return torch.stack((x, y), -1)


def _advance(bank, step):
    """SE(2) inverse motion on all stored XY. No update to the measured confidence."""
    x, y, confidence, age = bank.unbind(-1)
    dx, dy, yaw = step[:, :, None].unbind(1)
    c, s = yaw.cos(), yaw.sin()
    x, y = x - dx, y - dy
    age = age + DT
    moved = torch.stack((c*x + s*y, c*y - s*x, confidence, age), -1)
    return torch.where(((confidence != 0.) & (age < TTL - 1.e-5))[..., None], moved, 0.)


def _gravity_at_exposure(history, seconds):
    """Interpolate gravity from the latest 9 IMU samples. Never cross reset."""
    index = (GRAVITY_TICKS - seconds / DT).clamp(0., GRAVITY_TICKS)
    i = index.floor().long()
    rows = torch.arange(len(history), device=history.device)
    lo = history[rows, i]
    hi = history[rows, (i + 1).clamp_max(GRAVITY_TICKS)]
    return torch.lerp(lo, hi, (index - i.float())[:, None])


def _insert(bank, samples, pose, age):
    """Shift only the fresh lanes. New raised returns invalidate nearby support."""
    x, y, score = samples.unbind(-1)
    dx, dy, yaw = pose[:, :, None].unbind(1)
    c, s = yaw.cos(), yaw.sin()
    points = torch.stack((dx + c*x - s*y, dy + s*x + c*y, score, age[:, None].expand_as(x)), -1)
    points = torch.where((score != 0.)[..., None], points, 0.)
    merged = torch.cat((points, bank[:, :-POINTS]), 1)
    veto = points[:, 12:POINTS]
    x, y, conf, _ = merged.unbind(-1)
    d2 = (x[..., None] - veto[:, None, :, 0]).square() + (y[..., None] - veto[:, None, :, 1]).square()
    blocked = ((d2 < VETO_RADIUS**2) & (veto[:, None, :, 2] < 0.)).any(-1)
    return merged.masked_fill((blocked & (conf > 0.))[..., None], 0.)


class FootMemory(nn.Module):
    """16 local XY cells, each with separate support and obstacle slots."""

    def __init__(self):
        super().__init__()
        self.state_size = STATE_SIZE
        self.sensor = ToFFootprints()
        self.register_buffer("ordinal", torch.arange(SLOTS, dtype=torch.int32), persistent=False)
        # The read contains XY, signed confidence and observation age. The
        # query sees current proprioception (including phase) and waypoint.
        self.spatial = nn.Linear(READ_SIZE, 96, bias=False)
        self.query = nn.Linear(44 + 5, 96)
        self.mapper = nn.Sequential(nn.Tanh(), nn.Linear(96, 12, bias=False))
        nn.init.zeros_(self.mapper[-1].weight)
        self.local_read = False  # Existing checkpoints retain the fixed grid.
        self.frequency = None
        self.stationary_bootstrap = False
        self.action_enabled = True  # Eval may isolate the residual while retaining all ToF reads.
        self.read_mode = "all"   # Checkpoint profile or explicit evaluation override.

    @staticmethod
    def points(state):
        return state[:, -BANK_SIZE:-GRAVITY_TICKS*3].reshape(len(state), SLOTS, 4)

    @staticmethod
    def cached(state):
        return state[:, -STATE_SIZE:-BANK_SIZE]

    @torch.no_grad()
    def gravity_history(self, state, gravity):
        """Build the [N, GRAVITY_TICKS + 1, 3] IMU history used for exposure tilt."""
        gravity = gravity.detach()
        previous = state[:, -GRAVITY_TICKS*3:].reshape(-1, GRAVITY_TICKS, 3)
        if self.stationary_bootstrap:
            # Only an empty clock permits this initial stationary prior. Never
            # overwrite real history or use a later IMU sample in old frames.
            empty = previous.eq(0.).all(dim=(1, 2))
            previous = torch.where(empty[:, None, None], gravity[:, None], previous)
        return torch.cat((previous, gravity[:, None]), dim=1)

    def update(self, state, gravity, window, depth, age_s, ids):
        return self.observe(state, gravity, window, depth, age_s, ids)[0]

    @torch.no_grad()
    def observe(self, state, gravity, window, depth, age_s, ids, *, with_dense=False):
        """Advance at 50 Hz. A held frame never refreshes its timestamp or inserts twice."""
        bank = _advance(self.points(state), window[:, -1].detach())
        history = self.gravity_history(state, gravity)
        projection = None
        if len(ids):
            full = len(ids) == len(state)

            def fresh(x):
                return x if full else x.index_select(0, ids)

            age = fresh(age_s)
            usable = (age >= 0.) & (age <= GRAVITY_TICKS * DT)
            safe = torch.where(usable, age, 0.)
            tilt = _gravity_at_exposure(fresh(history), safe)
            offset = exposure_offset(fresh(window), safe)
            # The map uses FP32 timestamps. Preserve independent interpolation
            # for callers that store the sparse bank's timestamps differently.
            if with_dense and age.dtype == torch.float32:
                new, pixels = self.sensor(fresh(depth), tilt, with_dense=True)
                projection = (pixels, offset, usable, safe)
            else:
                new = self.sensor(fresh(depth), tilt)
            old = fresh(bank)
            written = _insert(old, new, offset, safe)
            # Unknown frames cannot refresh memory, evict known points or
            # overwrite entries without a valid IMU history after a reset.
            keep = usable & (new[..., 2] != 0.).any(-1)
            written = torch.where(keep[:, None, None], written, old)
            if full:
                bank = written
            else:
                bank.index_copy_(0, ids, written)
        packed = torch.cat((bank.flatten(1), history[:, 1:].flatten(1)), 1)
        return packed, history, projection

    def _local_best(self, points, centres):
        """Restrict evidence to actual reach. Missing quadrants remain unknown.

        Slots are [support/veto, FL/FR/RL/RR, quadrant], with one unmodified
        (forward, left, signed confidence, age) per slot. Front and rear
        windows may overlap. Left/right windows cannot, so a pair can share
        one bank pass without expanding 384 points across 32 queries.
        """
        x, y, conf, age = points.unbind(-1)
        right = (y < 0.).long()
        strength, veto = conf.abs(), conf < 0.
        valid = (strength > 0.) & (strength <= 1.) & (age >= 0.) & (age < TTL - 1.e-5)
        quality = strength * (1. - age / TTL)
        base = right * 4 + 16 * veto.long()
        # Valid scores lie in [0, 1]. At most 65536*384 fits in int32,
        # so the scatter does not need a 64-bit atomic per stored point.
        best = base.new_zeros(len(points), READ_SIZE // 4, dtype=torch.int32)
        for pair, reach in ((0, .120), (2, .165)):
            # +/-90 x 75 mm candidate grid plus sole/rim and sampling margin.
            cx, cy = centres[:, pair:pair+2].unbind(-1)
            dx = x - cx.gather(1, right)
            dy = y - cy.gather(1, right)
            distance = dx.abs()
            ok = valid & (distance <= reach) & (dy.abs() <= .110)
            cell = base + 4 * pair + 2 * (dx >= 0.) + (dy >= 0.)
            # Reward proximity on the 30 mm candidate spacing. A raised return
            # along the rear wheel's 110 mm centre line matters even at its ends.
            if pair:
                dx = torch.where(veto, (distance - .055).clamp_min(0.), dx)
            score = quality / (1. + (dx.square() + dy.square()) / .030**2)
            self._rank(best, cell, score, ok)
        return best

    def _rank(self, best, cell, score, valid):
        # The low digits break score ties toward the newest entry.
        key = (score * 65535.).to(best.dtype) * SLOTS + SLOTS - self.ordinal[:score.shape[1]]
        best.scatter_reduce_(1, cell, torch.where(valid, key, 0), reduce="amax", include_self=True)

    @torch.no_grad()
    def read(self, points, proprio=None, step=None, *, centres=None):
        """Read both signs in each local quadrant or the original 4x4 grid."""
        n = len(points)
        if self.read_mode == "off":
            return points.new_zeros(n, READ_SIZE)
        if self.read_mode == "latest":
            points = points[:, :POINTS]
        if self.local_read and self.read_mode != "grid":
            if centres is None:
                centres = touchdown_centres(proprio, step, self.frequency)
            best = self._local_best(points, centres)
        else:
            best = self._grid_best(points)
        slots = ((-best) % SLOTS).long()
        selected = points.gather(1, slots[..., None].expand(-1, -1, 4))
        return torch.where((best > 0)[..., None], selected, 0.).flatten(1)

    def _grid_best(self, points):
        x, y, conf, age = points.unbind(-1)
        valid = (conf != 0.) & (age >= 0.) & (age < TTL - 1.e-5) & (x >= -.40) & (x < .90) & (y.abs() < .42)
        # Split X at -0.20, 0, 0.28 and Y at -0.21, 0, 0.21 metres.
        col = (x >= -.20).long() + (x >= 0.) + (x >= .28)
        row = (y >= -.21).long() + (y >= 0.) + (y >= .21)
        cell = col * 4 + row + 16 * (conf < 0.).long()
        score = conf.abs() * (1. - age / TTL)
        # Also expose near-field preview before the first historical points
        # enter reach, while preferring points close to a front landing.
        score = score / (1. + 6. * (x - .40).clamp_min(0.))
        best = cell.new_zeros(len(points), READ_SIZE // 4)
        self._rank(best, cell, score, valid)
        return best

    def forward(self, read, sensors):
        """Learn a bounded joint correction from the same sensory evidence used online."""
        if read.shape != (*sensors.shape[:-1], READ_SIZE):
            raise ValueError("Expected one spatial memory read per control tick and robot")
        if not self.action_enabled:
            return sensors.new_zeros((*sensors.shape[:-1], 12))
        confidence = read[..., 2::4].abs()
        age = read[..., 3::4]
        # Scale the spatial contribution down with uncertainty. Empty memory
        # yields exactly zero even after the mapper has trained.
        evidence = read.unflatten(-1, (-1, 4)) * (confidence * (1. - age / TTL))[..., None]
        context = self.spatial(evidence.flatten(-2)) * self.query(sensors).sigmoid()
        return .08 * self.mapper(context).tanh()
