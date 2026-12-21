"""Privileged training-time actuator features. No simulator state after the action."""

import torch
from torch import nn

from .joint_layout import WHEEL_INDICES
from .physics_context import ENCODER_DIM, N_ACT, PD_DIM, PHYSICS_DIM, encoder_inputs
from .precision_mode import MLPLinear


MODES = ("baseline", "pd", "conditioned", "timed")
VERSION = 1
TICKS = 5
TICK_S = .004
LATENT = 32


class Drive(nn.Module):
    """Predict the servo effort, not the full contact-dependent substep motion.

    PD and conditioned use a single mean target at the initial pose. Timed uses
    the exact command switch per 4 ms tick and a constant-velocity prediction
    of the joint position at tick start. Never teacher-force future q or qd.
    """

    def __init__(self, mode):
        super().__init__()
        if mode not in MODES[1:]:
            raise ValueError(f"Unknown physics WM {mode}")
        self.mode = mode
        indices = [i for i in range(14) if i not in WHEEL_INDICES]
        self.register_buffer("actuated", torch.tensor(indices), persistent=False)
        self.register_buffer("ticks", torch.arange(TICKS, dtype=torch.float32)[:, None], persistent=False)
        self.encoder = None
        self.extra_dim = 0
        if mode != "pd":
            self.encoder = nn.Sequential(MLPLinear(ENCODER_DIM, 64), nn.SiLU(), MLPLinear(64, LATENT))
            self.extra_dim = LATENT
        if mode == "timed":
            self.extra_dim += TICKS * N_ACT + 1

    def encode(self, context):
        if context.shape[-1] != PHYSICS_DIM:
            raise ValueError(f"Expected {PHYSICS_DIM} physics values per lane")
        return self.encoder(encoder_inputs(context)) if self.encoder is not None else None

    def torques(self, q, qd, target, previous_target, delay, context):
        """Return Nm in actuator order, with time as the penultimate axis."""
        kp, kd, bias, lo, hi = context[..., None, :PD_DIM].split(N_ACT, -1)
        pos = q.index_select(-1, self.actuated).unsqueeze(-2)
        vel = qd.index_select(-1, self.actuated).unsqueeze(-2)
        if self.mode == "timed":
            old = self.ticks < (delay * TICKS).round().unsqueeze(-2)
            command = torch.where(old, previous_target.unsqueeze(-2), target.unsqueeze(-2))
            pos = pos + (self.ticks * TICK_S) * vel
        else:
            command = torch.lerp(target, previous_target, delay).unsqueeze(-2)
        return (kp * (command - pos + bias) - kd * vel).clamp(lo, hi)

    def forward(self, state, target, previous_target, delay, context, latent):
        torque = self.torques(state[4], state[5], target, previous_target, delay, context)
        mean = torque.mean(-2)
        if self.mode == "timed":
            # Keep order even when two schedules have the same mean. The main
            # 12-vector goes through RunningNorm, the time signal has fixed units.
            trace = (torque - mean.unsqueeze(-2)).flatten(-2) / 20.
            latent = torch.cat((latent, trace, delay), -1)
        return mean, latent
