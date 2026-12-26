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
CONDITIONED_LIMIT_RAD = .12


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

    def __init__(self, memory_dim, frequency, *, conditioned=False):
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
        self.conditioned = conditioned
        if conditioned:
            # Share one decoder over FL/FR/RL/RR. Each leg gets a distinct
            # 32-D projection of FMN + its own joint feedback and held point.
            self.mapper = nn.Sequential(nn.Linear(48, 32), nn.ELU(), nn.Linear(32, 3))
            output = self.mapper[-1]
        else:
            self.mapper = output = nn.Linear(128, 4 * 3 * 2)
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)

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

    def _conditioned(self, hidden, sensors, lock, centres, gate):
        """Read the held student target at every tick, including a centre hit.

        Body-relative XY, offset from nominal and confidence contribute five
        inputs. The other eleven local inputs are phase sin/cos and the
        sensed joint positions, velocities and last issued command. All
        operands have the same layout online and in time-major replay.
        """
        xy, confidence = lock.split((2, 1), -1)
        offset = ((xy - centres) / .09).clamp(-2., 2.)
        clock = sensors[..., None, 42:44].expand(*xy.shape)
        joints = sensors[..., 6:42].unflatten(-1, (3, 4, 3)).transpose(-3, -2).flatten(-2)
        features = torch.cat((hidden.unflatten(-1, (4, 32)), joints, clock,
                              xy / .4, offset, confidence), -1)
        action = self.mapper(features).tanh() * CONDITIONED_LIMIT_RAD
        authority = confidence.clamp(0., 1.) * gate[..., None]
        # An unknown cell or expired lock cannot issue a correction, even
        # with nonzero decoder biases. Final actuator limits stay in decode.
        delta = torch.where(authority > 0., action * authority, 0.).flatten(-2)
        return torch.zeros_like(delta) if self.ablate else delta

    def locked(self, memory, sensors, evidence, increment, initial, *, motion=None, done=None,
               centres=None, field_cost=None, selection=None):
        """Issue one student-selected point. Only the leg's own clock can replace it."""
        hidden, risk, scores = self._features(memory, sensors, evidence, increment)
        if centres is None:
            centres = touchdown_centres(sensors[..., :44], increment, self.frequency)
        if field_cost is not None and self.use_risk:
            if field_cost.shape != scores.shape or field_cost.dtype != torch.uint8:
                raise ValueError("Expected uint8 field costs per leg and candidate")
            scores = scores - (1.5 / 255.) * field_cost.float()
        support = candidate_lock.cell_evidence(evidence, centres, self.xy)
        # Lower-quality or older evidence should rank below stronger returns
        # at equal preference. Unknown and vetoed cells cannot win at all.
        scores = scores + support.clamp_min(1.e-6).log()
        lift, active, gate = candidate_lock.timing(sensors, self.phase, self.frequency)
        if selection is None:
            index = scores.detach().masked_fill(support <= 0., -torch.inf).argmax(-1)
        else:
            index = selection.choose(scores, support, lift, increment)
        if selection is not None and selection.replay is not None:
            # The sampled point remains fixed throughout the actual swing.
            lock = selection.replay["point_lock"].unflatten(-1, (4, 3))
        else:
            with torch.no_grad():
                confidence = support.gather(-1, index[..., None]).clamp_min(0.)
                if self.use_risk:
                    confidence *= (-risk.gather(-1, index[..., None])).sigmoid()
                proposal = torch.cat((centres + self.xy[index], confidence), -1)
                if motion is None:
                    lock = candidate_lock.advance(initial, proposal, lift, active, increment)
                else:
                    lock = candidate_lock.replay(initial, proposal, lift, active, motion, done)
                if selection is not None:
                    selection.lock = lock.flatten(-2).clone()
        if self.conditioned:
            correction = self._conditioned(hidden, sensors, lock, centres.detach(), gate)
        else:
            direction = ((lock[..., :2] - centres.detach()) / .09).clamp(-1., 1.)
            correction = self._correct(hidden, direction * lock[..., 2:] * gate[..., None])
        return risk, scores, index, correction, lock.flatten(-2)

    def forward(self, memory, sensors, evidence, increment):
        """Original per-tick action contract for existing V2 checkpoints."""
        if self.state_size or self.conditioned:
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
