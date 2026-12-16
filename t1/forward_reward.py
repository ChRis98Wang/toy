"""Differentiable gait and forward-shaping terms for the +X toy course."""

import torch
import torch.nn.functional as F


def stall_reward(net_vx):
    """Smooth signed penalty. At rest dr/dv = 4 sigmoid(2), including at v = 0."""
    return -0.16 * F.softplus((0.08 - net_vx) / 0.04)


def unloading_reward(expected, contact):
    """Balance the two leg groups, including single-leg swings and double support."""
    swing, off = 1.0 - expected, 1.0 - contact
    # A nearly empty swing group fades out instead of amplifying timing noise.
    lifted = (swing * off).sum(-1) / swing.sum(-1).clamp_min(1.0)
    lost = (expected * off).sum(-1) / expected.sum(-1).clamp_min(1.0)
    return 0.6 * (lifted - lost)


def clearance_error(stance, z, height):
    """Allow small ground compression without asking all four legs to lift."""
    grounded = (z.abs() - 0.003).relu()
    swing = F.smooth_l1_loss(z, height, beta=0.010, reduction="none")
    return torch.where(stance, grounded, swing).mean(-1)


def stride_rewards(vx, foot_velocity, z, stance, wave, expected, previous, contact):
    """Swing forward in mid-air and advance the base over loaded front feet.

    All velocities come from the same interval, in the world frame. The two
    rear wheels can roll during support and receive no stance velocity target.
    """
    foot_vx = foot_velocity[..., 0]
    # Retreating the body under a stationary leg must not earn swing credit.
    reach = foot_vx - vx.clamp_min(0.0).unsqueeze(-1)
    # Keep a gradient for an unloading foot even before it visibly clears
    # the floor. A fully loaded foot still gets no swing credit.
    airborne = (1.0 - contact) * torch.sigmoid((z - 0.006) / 0.005)
    swing = (~stance).to(vx.dtype)
    advance = swing * wave * airborne * torch.tanh(reach / 0.25)
    move = 0.5 * advance.sum(-1) / swing.sum(-1).clamp_min(1.0)

    # Credit at most the base speed, so dragging a planted foot backwards
    # cannot earn extra push. Keep the separate loaded-forefoot slip cost.
    drive = vx.unsqueeze(-1) - foot_vx[..., :2].clamp_min(0.0)
    slip2 = foot_velocity[..., :2, :2].square().sum(-1)
    planted = previous[..., :2] * contact[..., :2] * torch.exp(-slip2 / 0.10**2)
    weight = expected[..., :2]
    support = weight * planted * torch.tanh(drive / 0.15)
    push = 0.5 * support.sum(-1) / weight.sum(-1).clamp_min(1.0)
    return move, push
