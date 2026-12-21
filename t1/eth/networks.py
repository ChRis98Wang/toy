"""ETH TGI networks and body-frame state features adapted to QYRO T1."""

from __future__ import annotations

import torch
from torch import nn

from ..precision_mode import MLPLinear
from ..wheel_dynamics import any_contact, solve_wheels, substitute_spins
from .rotations import mat_to_6d, so3_exp, so3_log, yaw_mat


NUM_JOINTS = 14
NUM_ACTIONS = 12
NUM_FEET = 4


def mlp(inp: int, hidden: tuple[int, ...], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(MLPLinear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(MLPLinear(d, out))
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
        if x.shape[0] == 0 or (not self.count.is_cuda and self.count >= self.max_count):
            return
        n = x.shape[0]
        m, v = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        var = (self.var * self.count + v * n + delta.square() * self.count * n / tot) / tot
        mean = self.mean + delta * n / tot
        if self.count.is_cuda:
            # Never read a device scalar on the host, including during graph capture.
            active = self.count < self.max_count
            var = torch.where(active, var, self.var)
            mean = torch.where(active, mean, self.mean)
            tot = torch.where(active, tot, self.count)
        self.var.copy_(var)
        self.mean.copy_(mean)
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
        # The two rear heads now describe floor contact. Each of the eight
        # object slots adds a 4-value head plus an interval impact logit.
        output_dim = self.dyn_dim + 4 * self.nb + self.dyn_dim * self.nq + 8 * 5
        self.net = mlp(self.in_dim, hidden, output_dim, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        # Internal order: front feet, nine other bodies, then two sets of five.
        wheel_mask = joint_mask[2:4].repeat_interleave(5, dim=0)
        self.register_buffer("jmask", torch.cat((joint_mask[:2], joint_mask[4:], wheel_mask)).float())
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.dyn_dim, eps=1e-4)

    def enable_drive(self, mode):
        """Attach before moving to the GPU or constructing the WM optimizer.

        Local RNG scope keeps the policy, critic, FPM and rollout stream
        identical at initialization across ablations. Only the WM is widened.
        """
        from ..physics_wm import Drive
        with torch.random.fork_rng(devices=[]):
            self.drive = Drive(mode)
            if self.drive.extra_dim:
                first = self.net[0]
                wider = MLPLinear(self.in_dim + self.drive.extra_dim, first.out_features)
                with torch.no_grad():
                    wider.weight[:, :self.in_dim].copy_(first.weight)
                    wider.bias.copy_(first.bias)
                self.net[0] = wider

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

    def step_full(self, S, terrain, action, previous_action, phase, geo, return_wheels=False):
        """Return the successor state, foot logits, world forces and per-body load probabilities."""
        p, R, v, w, q, qd = S
        features = self.in_norm(self.inputs(S, terrain, action, previous_action, phase))
        if hasattr(self, "drive"):
            if "drive_features" not in geo:
                raise ValueError("Use the sampled deploy context with a physics-conditioned WM")
            if self.drive.extra_dim:
                features = torch.cat((features, geo["drive_features"]), -1)
        y = self.net(features)
        free, contact, mapping, objects = y.split(
            (self.dyn_dim, 4 * self.nb, self.dyn_dim * self.nq, 40), dim=-1
        )
        contact = contact.unflatten(-1, (self.nb, 4))
        objects = objects.unflatten(-1, (2, 4, 5))
        wheel_params = torch.cat((contact[..., 2:4, None, :], objects[..., :4]), -2)
        wheel = solve_wheels(geo["wheel"], wheel_params, objects[..., 4], .020, self.F0)
        mapping = mapping.unflatten(-1, (self.dyn_dim, self.nq))
        H = yaw_mat(R)

        def nonwheel(t):
            return torch.cat((t[..., :2, :], t[..., 4:, :]), -2)

        contact = nonwheel(contact)
        phi = torch.cat((geo["phi"][..., :2], geo["phi"][..., 4:]), -1)
        normal, point = nonwheel(geo["n"]), nonwheel(geo["x"])
        gate = torch.sigmoid((self.GATE_EPS - phi) / self.GATE_TAU)
        load = gate * contact[..., 0].sigmoid()
        magnitude = load * nn.functional.softplus(contact[..., 1]) * self.F0
        direction = nn.functional.pad(contact[..., 2:4], (0, 1))
        direction = (H.unsqueeze(-3) @ direction.unsqueeze(-1)).squeeze(-1)
        tangent = direction - (direction * normal).sum(-1, keepdim=True) * normal
        norm = (tangent.square().sum(-1, keepdim=True) + 1e-8).sqrt()
        mu = self.MU
        if "floor_mu" in geo:
            # The nearest surface is x - phi*n. Distinguish the z=0 plane
            # from upward-facing toy tops before assigning floor friction.
            floor = (normal[..., 2] > .9999) & ((point[..., 2] - phi).abs() < 1e-5)
            mu = torch.where(floor, geo["floor_mu"], self.MU).unsqueeze(-1)
        force = magnitude.unsqueeze(-1) * (normal + mu * norm.tanh() * tangent / norm)

        # Preserve individual lever arms until after J^T F. Opposing forces
        # at different points may cancel in translation but still apply torque.
        body_force = torch.cat((force[..., :2, :], wheel["force"].sum(-2), force[..., 2:, :]), -2)
        support = any_contact(wheel["load"][..., :2])
        body_load = torch.cat((load[..., :2], support, load[..., 2:]), -1)
        point = torch.cat((point, geo["wheel"]["point"].flatten(-3, -2)), -2)
        force = torch.cat((force, wheel["force"].flatten(-3, -2)), -2)

        # Generalized force J(s)^T F, in the base frame for the floating-base coordinates.
        force_w = force.sum(-2)
        moment_w = torch.cross(point - p.unsqueeze(-2), force, dim=-1).sum(-2)
        lever = point.unsqueeze(-2) - geo["org"].unsqueeze(-3)
        moment = torch.cross(lever, force.unsqueeze(-2).expand_as(lever), dim=-1)
        joint_torque = ((geo["ax"].unsqueeze(-3) * moment).sum(-1) * self.jmask).sum(-2)
        if "rolling_moment" in wheel:
            # A pure contact moment contributes once per wheel to the
            # base and to the same joint chain as its floor contact.
            rolling = wheel["rolling_moment"]
            moment_w = moment_w + rolling.sum(-2)
            projected = (geo["ax"].unsqueeze(-3) * rolling.unsqueeze(-2)).sum(-1)
            joint_torque = joint_torque + (projected * self.jmask[-10::5]).sum(-2)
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
        # The passive spin is integrated by the contact module.
        # Mapping handles base and leg coupling without adding the axle torque twice.
        q1 = substitute_spins(q + dq, q[..., 9:14:4] + wheel["angle"])
        qd1 = substitute_spins(qd + dqd, wheel["speed"])
        logits = torch.logit(body_load[..., :NUM_FEET].clamp(1e-5, 1.0 - 1e-5))
        result = (p1, R1, v1, w1, q1, qd1), logits, body_force, body_load
        return (*result, wheel) if return_wheels else result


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
