"""Sensor-only per-leg landing choices. No scene, IK or teacher inputs."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import candidate_lock
from .candidate_lock import LOCK_VERSION as LOCK_VERSION
from .foot_memory import READ_SIZE, touchdown_centres
from .gait import DT

CELLS = 49
MAX_DELTA_RAD = .05


def observed_legs(evidence):
    """At least one recent signed return in the leg's four quadrants."""
    confidence = evidence.unflatten(-1, (2, 4, 4, 4))[..., 2]
    return confidence.ne(0).any(dim=(-3, -1))


def offsets():
    """Heading-frame offsets in metres, in the teacher's candidate order."""
    xy = torch.meshgrid(torch.linspace(-.09, .09, 7), torch.linspace(-.075, .075, 7), indexing="ij")
    return torch.stack(xy, -1).reshape(CELLS, 2)


class CandidateRisk(nn.Module):
    """Rank candidate centres by preference and predicted footprint clearance."""

    def __init__(self, memory_dim, frequency):
        super().__init__()
        if frequency not in (1.92, 2.56, 3.20):
            raise ValueError("Candidate selection requires a PrecisionTrot clock")
        self.frequency = frequency
        self.ablate = False
        self.state_size = 0
        self.use_risk = True
        self.register_buffer("xy", offsets(), persistent=False)
        self.register_buffer("phase", torch.tensor([0., .5, .5, 0.]), persistent=False)
        self.encoder = nn.Sequential(nn.Linear(memory_dim + 49 + READ_SIZE + 1, 128), nn.ELU())
        self.predict = nn.Linear(128, 4 * CELLS * 2)
        self.mapper = nn.Linear(128, 4 * 3 * 2)
        nn.init.zeros_(self.mapper.weight)
        nn.init.zeros_(self.mapper.bias)

    def set_lock(self, *, use_risk=True):
        if type(use_risk) is not bool:
            raise ValueError("Expected boolean candidate_use_risk")
        self.use_risk = use_risk
        if not self.state_size:
            self.state_size = candidate_lock.LOCK_SIZE
            # An older strict loader must never silently remove the lock.
            self.register_buffer("_visible_swing_v1", self.xy.new_ones((), dtype=torch.uint8))

    def _features(self, memory, sensors, evidence, increment):
        speed = (increment[..., :1].detach() / DT).clamp(-1., 1.)
        hidden = self.encoder(torch.cat((memory, sensors, evidence.detach(), speed), -1))
        risk, preference = self.predict(hidden).unflatten(-1, (4, 2, CELLS)).unbind(-2)
        # A leg's classifier only learns from footprint labels. Neither the
        # ranking objective nor action imitation can directly change its logits.
        scores = preference - 2. * F.softplus(risk.detach()) if self.use_risk else preference
        return hidden, risk, scores

    def _correct(self, hidden, direction):
        basis = self.mapper(hidden).unflatten(-1, (4, 3, 2))
        delta = (basis * direction.unsqueeze(-2)).sum(-1).tanh().flatten(-2) * MAX_DELTA_RAD
        return torch.zeros_like(delta) if self.ablate else delta

    def locked(self, memory, sensors, evidence, increment, initial, *, motion=None, done=None, centres=None):
        """Issue one student-selected point. Only the leg's own clock can replace it."""
        hidden, risk, scores = self._features(memory, sensors, evidence, increment)
        if centres is None:
            centres = touchdown_centres(sensors[..., :44], increment, self.frequency)
        support = candidate_lock.cell_evidence(evidence, centres, self.xy)
        # Lower-quality or older evidence should rank below stronger returns
        # at equal preference. Unknown and vetoed cells cannot win at all.
        scores = scores + support.clamp_min(1.e-6).log()
        with torch.no_grad():
            index = scores.masked_fill(support <= 0., -torch.inf).argmax(-1)
            confidence = support.gather(-1, index[..., None]).clamp_min(0.)
            if self.use_risk:
                confidence *= (-risk.gather(-1, index[..., None])).sigmoid()
            proposal = torch.cat((centres + self.xy[index], confidence), -1)
            lift, active, gate = candidate_lock.timing(sensors, self.phase, self.frequency)
            if motion is None:
                lock = candidate_lock.advance(initial, proposal, lift, active, increment)
            else:
                lock = candidate_lock.replay(initial, proposal, lift, active, motion, done)
            direction = ((lock[..., :2] - centres) / .09).clamp(-1., 1.)
            direction = direction * lock[..., 2:] * gate[..., None]
        return risk, scores, index, self._correct(hidden, direction), lock.flatten(-2)

    def forward(self, memory, sensors, evidence, increment):
        """Original per-tick action contract for existing V2 checkpoints."""
        if self.state_size:
            raise ValueError("Visible swing selection requires per-lane lock state")
        hidden, risk, scores = self._features(memory, sensors, evidence, increment)
        with torch.no_grad():
            index = scores.argmax(-1)
            confidence = (-risk.gather(-1, index[..., None])).sigmoid()
            sine, cosine = sensors[..., 42:44].unbind(-1)
            u = (torch.atan2(sine, cosine)[..., None] / math.tau + self.phase
                 + self.frequency * DT - .05).remainder(1.)
            active = (u < .40) & ((sine != 0.) | (cosine != 0.))[..., None]
            # At a blind start, the ordinary policy stays in command.
            active &= observed_legs(evidence)
            gate = torch.where(active, torch.sin(math.pi * u / .40).square(), 0.)
            direction = (self.xy[index] / .09) * confidence * gate[..., None]
        return risk, scores, index, self._correct(hidden, direction)
