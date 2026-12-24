"""Sensor-only per-leg landing choices. No scene, IK or teacher inputs."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .foot_memory import READ_SIZE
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
        self.register_buffer("xy", offsets(), persistent=False)
        self.register_buffer("phase", torch.tensor([0., .5, .5, 0.]), persistent=False)
        self.encoder = nn.Sequential(nn.Linear(memory_dim + 49 + READ_SIZE + 1, 128), nn.ELU())
        self.predict = nn.Linear(128, 4 * CELLS * 2)
        self.mapper = nn.Linear(128, 4 * 3 * 2)
        nn.init.zeros_(self.mapper.weight)
        nn.init.zeros_(self.mapper.bias)

    def forward(self, memory, sensors, evidence, increment):
        speed = (increment[..., :1].detach() / DT).clamp(-1., 1.)
        hidden = self.encoder(torch.cat((memory, sensors, evidence.detach(), speed), -1))
        risk, preference = self.predict(hidden).unflatten(-1, (4, 2, CELLS)).unbind(-2)
        # A leg's classifier only learns from footprint labels. Neither the
        # ranking objective nor action imitation can directly change its logits.
        scores = preference - 2. * F.softplus(risk.detach())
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
        basis = self.mapper(hidden).unflatten(-1, (4, 3, 2))
        delta = (basis * direction.unsqueeze(-2)).sum(-1).tanh().flatten(-2) * MAX_DELTA_RAD
        return risk, scores, index, torch.zeros_like(delta) if self.ablate else delta
