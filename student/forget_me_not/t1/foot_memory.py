"""Explicit, short-range support evidence in the robot's current heading frame.

The bank belongs to each controller's recurrent state, never to module globals.
Only policy ToF, projected gravity and detached FMN increments write to it.
"""
import torch
from torch import nn

from .footprint_tof import ToFFootprints
from .gait import DT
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
        self.register_buffer("ordinal", torch.arange(SLOTS), persistent=False)
        # The read contains XY, signed confidence and observation age. The
        # query sees current proprioception (including phase) and waypoint.
        self.spatial = nn.Linear(READ_SIZE, 96, bias=False)
        self.query = nn.Linear(44 + 5, 96)
        self.mapper = nn.Sequential(nn.Tanh(), nn.Linear(96, 12, bias=False))
        nn.init.zeros_(self.mapper[-1].weight)
        self.read_mode = "all"   # Evaluation only: latest or off.

    @staticmethod
    def points(state):
        return state[:, -BANK_SIZE:-GRAVITY_TICKS*3].reshape(len(state), SLOTS, 4)

    @staticmethod
    def cached(state):
        return state[:, -STATE_SIZE:-BANK_SIZE]

    @torch.no_grad()
    def update(self, state, gravity, window, depth, age_s, ids):
        """Advance at 50 Hz. A held frame never refreshes its timestamp or inserts twice."""
        bank = _advance(self.points(state), window[:, -1].detach())
        gravity = gravity.detach()
        history = torch.cat((state[:, -GRAVITY_TICKS*3:].reshape(-1, GRAVITY_TICKS, 3),
                             gravity[:, None]), dim=1)
        if len(ids):
            full = len(ids) == len(state)

            def fresh(x):
                return x if full else x.index_select(0, ids)

            age = fresh(age_s)
            usable = (age >= 0.) & (age <= GRAVITY_TICKS * DT)
            safe = torch.where(usable, age, 0.)
            tilt = _gravity_at_exposure(fresh(history), safe)
            new = self.sensor(fresh(depth), tilt)
            offset = exposure_offset(fresh(window), safe)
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
        return torch.cat((bank.flatten(1), history[:, 1:].flatten(1)), 1)

    @torch.no_grad()
    def read(self, points):
        """Select the best candidate per cell and sign. Retain precise unquantized XY.

        No host sync, ragged buffers or cross-lane lookup. A 4x4 partition covers
        the front/rear and left/right landing zones. Keep both obstacle and
        support evidence even if they share a cell. Tie-break toward newer points.
        """
        n = len(points)
        if self.read_mode == "off":
            return points.new_zeros(n, READ_SIZE)
        if self.read_mode == "latest":
            points = points[:, :POINTS]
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
        key = (score * 65535.).long() * SLOTS + SLOTS - self.ordinal[:points.shape[1]]
        key = torch.where(valid, key, 0)
        best = cell.new_zeros(n, READ_SIZE // 4)
        best.scatter_reduce_(1, cell, key, reduce="amax", include_self=True)
        slots = (-best) % SLOTS
        selected = points.gather(1, slots[..., None].expand(-1, -1, 4))
        return torch.where((best > 0)[..., None], selected, 0.).flatten(1)

    def forward(self, read, sensors):
        """Learn a bounded joint correction from the same sensory evidence used online."""
        if read.shape != (*sensors.shape[:-1], READ_SIZE):
            raise ValueError("Expected one spatial memory read per control tick and robot")
        confidence = read[..., 2::4].abs()
        age = read[..., 3::4]
        # Scale the spatial contribution down with uncertainty. Empty memory
        # yields exactly zero even after the mapper has trained.
        evidence = read.unflatten(-1, (-1, 4)) * (confidence * (1. - age / TTL))[..., None]
        context = self.spatial(evidence.flatten(-2)) * self.query(sensors).sigmoid()
        return .08 * self.mapper(context).tanh()
