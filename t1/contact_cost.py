"""Costs for continuing after impact. Only real contacts enter episode statistics."""

import torch

from .wheel_dynamics import any_contact


def collision_cost(events, severity, duration_s, impulse_ns, *, event_weight=2.5):
    """Charge each onset and log peak once, plus a drag cost until separation."""
    return event_weight * events + 1.5 * severity + 20.0 * duration_s + 0.1 * impulse_ns


def body_gaps(probes):
    """Map 25 swept probes onto WM force heads FL/FR/RL/RR, shanks, thighs, base."""
    return torch.cat((
        probes[..., :2],
        probes[..., 8:18].unflatten(-1, (2, 5)).amin(-1),
        torch.minimum(probes[..., 2:4], probes[..., 4:6]),
        torch.minimum(probes[..., 6:8], probes[..., 18:20]),
        probes[..., 20:],
    ), -1)


def imagined_cost(gaps, forces, previous, dt, *, wheel=None, event_weight=2.5):
    """Use predicted wheel toy forces only. Other bodies retain the swept proxy."""
    occupancy = torch.sigmoid(-gaps / 0.005)
    magnitude = forces.norm(dim=-1)
    if wheel is not None:
        # Keep the closing geometry gradient, including impacts between states.
        # Never bill floor support, even as the wheel rolls into a riser.
        hit = any_contact(wheel["hit"])
        rolling = torch.maximum(occupancy[..., 2:4], hit)
        occupancy = torch.cat((occupancy[..., :2], rolling, occupancy[..., 4:]), -1)
        toy_force = wheel["force"][..., 1:, :].norm(dim=-1).sum(-1)
        magnitude = torch.cat((magnitude[..., :2], toy_force, magnitude[..., 4:]), -1)
    onset = (occupancy - previous).relu()
    cost = collision_cost(
        onset.sum(-1), (onset * torch.log1p(magnitude / 20.0)).sum(-1),
        dt * occupancy.amax(-1), dt * (occupancy * magnitude).sum(-1), event_weight=event_weight,
    )
    return cost, occupancy.detach()
