"""Costs for continuing after impact. Only real contacts enter episode statistics."""

import torch


def collision_cost(events, severity, duration_s, impulse_ns):
    """Charge each onset and log peak once, plus a drag cost until separation."""
    return 2.5 * events + 1.5 * severity + 20.0 * duration_s + 0.1 * impulse_ns


def body_gaps(probes):
    """Map 25 swept probes onto WM force heads FL/FR/RL/RR, shanks, thighs, base."""
    return torch.cat((
        probes[..., :2],
        probes[..., 8:18].unflatten(-1, (2, 5)).amin(-1),
        torch.minimum(probes[..., 2:4], probes[..., 4:6]),
        torch.minimum(probes[..., 6:8], probes[..., 18:20]),
        probes[..., 20:],
    ), -1)


def imagined_cost(gaps, forces, previous, dt):
    """Approximate onsets and force using toy proximity, never total ground load.

    The WM predicts average forces by body, not peaks on individual toys.
    Only gate each force by its own swept clearance. Detach the previous
    occupancy so the policy cannot reduce future cost by hitting earlier.
    """
    occupancy = torch.sigmoid(-gaps / 0.005)
    onset = (occupancy - previous).relu()
    magnitude = forces.norm(dim=-1)
    cost = collision_cost(
        onset.sum(-1), (onset * torch.log1p(magnitude / 20.0)).sum(-1),
        dt * occupancy.amax(-1), dt * (occupancy * magnitude).sum(-1),
    )
    return cost, occupancy.detach()
