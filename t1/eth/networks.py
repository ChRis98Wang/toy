"""ETH TGI networks and body-frame state features adapted to QYRO T1."""

from __future__ import annotations

import torch
from torch import nn

from .rotations import mat_to_6d, so3_exp, so3_log, yaw_mat


NUM_JOINTS = 14
NUM_ACTIONS = 12
NUM_FEET = 4


def mlp(inp: int, hidden: tuple[int, ...], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Running mean and variance for the last dimension."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.reshape(-1, x.shape[-1]).float()
        if x.shape[0] == 0 or self.count >= self.max_count:
            return
        n = x.shape[0]
        m, v = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        self.var.copy_((self.var * self.count + v * n + delta.square() * self.count * n / tot) / tot)
        self.mean += delta * n / tot
        self.count.copy_(tot)

    def forward(self, x):
        return (x - self.mean) / self.std()

    def std(self):
        return (self.var + self.eps**2).sqrt()


def invariant_features(S):
    """Tilt in the heading frame, body-frame velocities and the 14 joint states."""
    _, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat((
        mat_to_6d(H.transpose(-1, -2) @ R),
        (Rt @ v.unsqueeze(-1)).squeeze(-1),
        (Rt @ w.unsqueeze(-1)).squeeze(-1),
        q, qd,
    ), dim=-1)


class ImpulseWorldModel(nn.Module):
    """ETH ANYmal model with a free state increment plus the effect of J(s)^T F."""

    GATE_EPS, GATE_TAU = 0.04, 0.01
    F0, MU = 100.0, 1.0
    Q_SCALE = (500.0, 100.0, 50.0)

    def __init__(self, terrain_dim: int, hidden: tuple[int, ...], joint_mask: torch.Tensor):
        super().__init__()
        self.dyn_dim = 12 + 2 * NUM_JOINTS
        self.in_dim = self.dyn_dim + terrain_dim + 2 * NUM_ACTIONS + 2
        self.nb, n_joints = joint_mask.shape
        self.nq = 6 + n_joints
        output_dim = self.dyn_dim + 4 * self.nb + self.dyn_dim * self.nq
        self.net = mlp(self.in_dim, hidden, output_dim, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("jmask", joint_mask.float())
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.dyn_dim, eps=1e-4)

    @staticmethod
    def inputs(S, terrain, action, previous_action, phase):
        angle = phase * (2 * torch.pi)
        clock = torch.stack((angle.sin(), angle.cos()), dim=-1)
        return torch.cat((invariant_features(S), terrain, action, previous_action, clock), dim=-1)

    @staticmethod
    def targets(S, S1):
        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        Ht = yaw_mat(R).transpose(-1, -2)
        Rt = R.transpose(-1, -2)
        return torch.cat((
            (Ht @ (p1 - p).unsqueeze(-1)).squeeze(-1),
            so3_log(Rt @ R1),
            (Rt @ (v1 - v).unsqueeze(-1)).squeeze(-1),
            (Rt @ (w1 - w).unsqueeze(-1)).squeeze(-1),
            q1 - q, qd1 - qd,
        ), dim=-1)

    def step_full(self, S, terrain, action, previous_action, phase, geo):
        """Return the successor state, foot logits, world forces and per-body load probabilities."""
        p, R, v, w, q, qd = S
        y = self.net(self.in_norm(self.inputs(S, terrain, action, previous_action, phase)))
        free, contact, mapping = y.split((self.dyn_dim, 4 * self.nb, self.dyn_dim * self.nq), dim=-1)
        contact = contact.unflatten(-1, (self.nb, 4))
        mapping = mapping.unflatten(-1, (self.dyn_dim, self.nq))
        H = yaw_mat(R)

        phi, normal, point = geo["phi"], geo["n"], geo["x"]
        gate = torch.sigmoid((self.GATE_EPS - phi) / self.GATE_TAU)
        load = gate * contact[..., 0].sigmoid()
        magnitude = load * nn.functional.softplus(contact[..., 1]) * self.F0
        direction = nn.functional.pad(contact[..., 2:4], (0, 1))
        direction = (H.unsqueeze(-3) @ direction.unsqueeze(-1)).squeeze(-1)
        tangent = direction - (direction * normal).sum(-1, keepdim=True) * normal
        norm = (tangent.square().sum(-1, keepdim=True) + 1e-8).sqrt()
        force = magnitude.unsqueeze(-1) * (normal + self.MU * norm.tanh() * tangent / norm)

        # Generalized force J(s)^T F, in the base frame for the floating-base coordinates.
        force_w = force.sum(-2)
        moment_w = torch.cross(point - p.unsqueeze(-2), force, dim=-1).sum(-2)
        lever = point.unsqueeze(-2) - geo["org"].unsqueeze(-3)
        moment = torch.cross(lever, force.unsqueeze(-2).expand_as(lever), dim=-1)
        joint_torque = ((geo["ax"].unsqueeze(-3) * moment).sum(-1) * self.jmask).sum(-2)
        Rt = R.transpose(-1, -2)
        fs, ms, ts = self.Q_SCALE
        generalized_force = torch.cat((
            (Rt @ force_w.unsqueeze(-1)).squeeze(-1) / fs,
            (Rt @ moment_w.unsqueeze(-1)).squeeze(-1) / ms,
            joint_torque / ts,
        ), dim=-1)
        increment = free + (mapping @ generalized_force.unsqueeze(-1)).squeeze(-1)
        d = increment * self.out_norm.std() + self.out_norm.mean
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, NUM_JOINTS, NUM_JOINTS), dim=-1)
        p1 = p + (H @ dp.unsqueeze(-1)).squeeze(-1)
        R1 = R @ so3_exp(dth)
        v1 = v + (R @ dv.unsqueeze(-1)).squeeze(-1)
        w1 = w + (R @ dw.unsqueeze(-1)).squeeze(-1)
        logits = torch.logit(load[..., :NUM_FEET].clamp(1e-5, 1.0 - 1e-5))
        return (p1, R1, v1, w1, q + dq, qd + dqd), logits, force, load


class Policy(nn.Module):
    """ETH policy MLP with normalized proprioception and separate terrain observations."""

    def __init__(self, obs_dim: int, extra_dim: int, hidden: tuple[int, ...]):
        super().__init__()
        self.net = mlp(obs_dim + extra_dim, hidden, NUM_ACTIONS)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.extra_norm = RunningNorm(extra_dim)

    def forward(self, obs, extra):
        x = torch.cat((self.obs_norm(obs), self.extra_norm(extra)), dim=-1)
        return self.net(x).tanh()


class Critic(nn.Module):
    def __init__(self, in_dim: int, hidden: tuple[int, ...]):
        super().__init__()
        self.net = mlp(in_dim, hidden, 1)
        self.norm = RunningNorm(in_dim)

    def forward(self, x):
        return self.net(self.norm(x)).squeeze(-1)
