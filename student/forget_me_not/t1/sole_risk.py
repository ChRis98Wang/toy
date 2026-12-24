"""Per-leg severity and time of impact from available student observations."""
import torch
from torch import nn
from torch.nn import functional as F

from .foot_memory import TTL
from .future_risk import MAX_CORRECTION_RAD
from .sole_memory import WIDTH

VERSION = "sole_peak_2_6_v1"
NEAR = 2


def impact_masses(logits):
    """Disjoint (40 ms, 120 ms) outcomes, excluding (clear, clear).

    Each horizon describes its maximum severity. An early light hit
    followed by a heavy one stays distinct from a light-only window.
    """
    hit, severe, early_light, early_if_hard, hard_if_early = logits.float().sigmoid().unbind(-1)
    light = hit * (1. - severe)
    hard = hit * severe
    early = hard * early_if_hard
    return torch.stack((light * early_light, early * (1. - hard_if_early), early * hard_if_early,
                        light * (1. - early_light), hard * (1. - early_if_hard)), -1)


def near_probabilities(logits):
    """Marginalize the 120 ms severity. Every 40 ms event is a 120 ms event."""
    masses = impact_masses(logits)
    return torch.stack((masses[..., :3].sum(-1), masses[..., 2]), -1)


class SoleRisk(nn.Module):
    """Joint proposal, own quadrant evidence and leg-specific temporal read."""

    def __init__(self, memory_dim):
        super().__init__()
        self.shared = nn.Linear(memory_dim + 49, 48)
        self.local = nn.Linear(WIDTH + 6 + 8 * 4 + 3, 48)
        self.predict = nn.Sequential(nn.ELU(), nn.Linear(48, 5))
        self.correct = nn.Sequential(nn.ELU(), nn.Linear(48, 5 * 3))
        with torch.no_grad():
            self.predict[-1].bias.copy_(torch.tensor([-3., -1.5, 0., 0., 0.]))
            nn.init.zeros_(self.correct[-1].weight)
            nn.init.zeros_(self.correct[-1].bias)
        self.enabled = True

    def forward(self, memory, sensors, evidence, proposal, sole, context):
        cells = evidence.detach().unflatten(-1, (2, 4, 4, 4)).transpose(-4, -3)
        xy, confidence, age = cells.split((2, 1, 1), -1)
        spatial = torch.cat((xy * 4., confidence, age / TTL), -1).flatten(-3)
        local = torch.cat((context, sole, spatial, proposal.detach().unflatten(-1, (4, 3))), -1)
        x = self.local(local) + self.shared(torch.cat((memory, sensors), -1)).unsqueeze(-2)
        logits = self.predict(x)
        # Gates sum to P(contact in 120 ms). The action loss learns the
        # directions, without using logits as a free control channel.
        gates = impact_masses(logits.detach())
        moves = self.correct(x).unflatten(-1, (5, 3)).tanh()
        delta = MAX_CORRECTION_RAD * (moves * gates[..., None]).sum(-2).flatten(-2)
        return logits, delta if self.enabled else torch.zeros_like(delta)


def timing_sums(logits, target, near, valid, scale):
    """Conditional timing NLL on the same complete student windows as the 120 ms NLL."""
    safe = torch.where(valid[..., None, None], logits.float(), 0.)
    hit, hard = target.unbind(-1)
    early, early_hard = near.unbind(-1)
    masks = torch.stack((hit & ~hard, hard, hard & early), -1)
    labels = torch.stack((early, early, early_hard), -1).float()
    nll = F.binary_cross_entropy_with_logits(safe[..., 2:], labels, reduction="none")
    loss = ((nll * masks).sum(-1).mean(-1) * valid).sum() * scale
    with torch.no_grad():
        p = near_probabilities(safe)
        y = near.float()
        sums = torch.stack((y, p, (p - y).square()))
        sums = (sums * valid[..., None, None]).mean(-2).sum((1, 2)) * scale
        metrics = {"timing_risk_loss": loss.detach()}
        for name, values in zip(("rate", "pred", "brier"), sums.unbind()):
            metrics["near_contact_" + name], metrics["near_hard_" + name] = values.unbind()
    return loss, metrics
