"""Short-horizon contact allocator for a T1 trot, pure Torch in the hot path.

This is a fixed-iteration, linearized wrench fit, not a certificate of dynamic
reachability. All candidate and time dimensions are batched. The solver checks
its projected answer and rejects candidates outside limits. No future measured
contact, pose, velocity or force may be used to build a candidate.
"""
from dataclasses import dataclass

import torch
from torch.nn.functional import normalize

from .rom import MASS, INERTIA, DAMPING, integrate, wheel_coefficients

# Bit flags. Residuals have their own units and should be logged individually.
NO_SUPPORT, UNREACHABLE, TORQUE, WRENCH, ROLL, SLIDE, NUMERIC, CONE = (1, 2, 4, 8, 16, 32, 64, 128)
REASONS = {NO_SUPPORT: "no_support", UNREACHABLE: "unreachable", TORQUE: "joint_torque",
           WRENCH: "wrench", ROLL: "rolling", SLIDE: "lateral", NUMERIC: "numerical", CONE: "friction"}


@dataclass
class ForcePlan:
    forces: torch.Tensor
    rom_state: torch.Tensor
    feasible: torch.Tensor
    cost: torch.Tensor
    reason: torch.Tensor
    residual: torch.Tensor
    points: torch.Tensor
    slip: torch.Tensor
    torque: torch.Tensor | None
    costs: dict[str, torch.Tensor]
    violations: dict[str, torch.Tensor]
    violation: torch.Tensor


def _skew(r):
    x, y, z = r.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).unflatten(-1, (3, 3))


def _allocator(A, ridge, cpu_reference):
    """Damped pseudoinverse. The CPU reference independently fits the primal LS."""
    if cpu_reference:
        import numpy as np
        if A.device.type != "cpu":
            raise ValueError("Use CPU tensors for the independent reference")
        rows, cols = A.shape[-2:]
        tgt = np.eye(rows + cols, rows)
        reg = np.sqrt(ridge) * np.eye(cols)
        maps = [np.linalg.lstsq(np.vstack((m, reg)), tgt, rcond=None)[0]
                if np.isfinite(m).all() else np.full((cols, rows), np.nan)
                for m in A.reshape(-1, rows, cols).double().numpy()]
        return A.new_tensor(np.stack(maps)).view(*A.shape[:-2], cols, rows), False
    G = A @ A.transpose(-1, -2)
    G.diagonal(dim1=-1, dim2=-2).add_(ridge)
    # Keep the solver status on device. Unsolved systems are never feasible.
    X, info = torch.linalg.solve_ex(G, A, check_errors=False)
    return X.transpose(-1, -2), (info != 0).any(-1)


@torch.no_grad()
def plan_forces(state, geometry, candidates, schedule, reference=None, limits=None, *, cpu_reference=False):
    """Fit point forces for each candidate. World-frame SI units, z up.

    state [B,11], candidates [B,K,H,4,3] (predicted contact locations, including
    rolling) or [B,K,4,3] (fixed touchdown anchors, rolling is propagated here).
    schedule [B,K,H,4] or [B,H,4] denotes loaded feet, ordered FL FR RL RR.
    Geometry fields are tensors [B,K,H,...], [B,H,...], [B,...] or constants:
      axle, hub, hub_velocity, carrier_omega [2,3], carrier_acc [2],
      normal [4,3], jacobian [4,3,3] (d position / d joint), bias [4,3].
    Optional reachable mask [B,K]. Omitting J disables the torque check and
    returns torque=None. Without hub kinematics assume upright wheels carried
    with the CoM. Provide planned hub velocities whenever available.
    reference: acc and moment [3] with the same batching. limits: dt (scalar
    or H intervals), mu, torque, static, force_tol, moment_tol, roll_tol,
    side_tol. A zero reason indicates acceptance by the supplied checks.
    """
    geometry, reference, limits = geometry or {}, reference or {}, limits or {}
    if state.ndim != 2 or state.shape[1] != 11 or state.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected state [B,11], float32 or float64")
    if candidates.ndim not in (4, 5) or candidates.shape[-2:] != (4, 3):
        raise ValueError("Expected world candidate points [B,K,(H),4,3]")
    B, K = candidates.shape[:2]
    H = schedule.shape[-2]
    if not min(B, K, H) or B != len(state) or schedule.ndim not in (3, 4):
        raise ValueError("Need positive B,K,H and a batched support schedule")
    case = (B, K, H)
    tensor = lambda v: torch.as_tensor(v, device=state.device, dtype=state.dtype)
    def field(values, name, tail, default):
        x = tensor(values.get(name, default))
        leading = x.ndim - len(tail)
        if leading == 1:
            x = x[:, None, None]
        elif leading == 2:
            x = x[:, None]
        return torch.broadcast_to(x, case + tail)

    support = schedule[:, None] if schedule.ndim == 3 else schedule
    support = support.to(device=state.device, dtype=torch.bool).expand(*case, 4)
    active = support[..., None]
    wheels = support[..., 2:]
    x0 = state[:, None].expand(B, K, 11)
    dt = tensor(limits.get("dt", .02)).reshape(-1, 1).expand(H, 1)
    J = tensor(limits.get("inertia", INERTIA))
    damping = tensor(limits.get("damping", DAMPING))
    mass, mu = limits.get("mass", MASS), limits.get("mu", .7)
    torque_limit = limits.get("torque", 32.)
    static = limits.get("static", False)
    if min(mass, torque_limit) <= 0 or mu < 0:
        raise ValueError("Mass and torque limit must be positive, friction nonnegative")
    alpha, gain, kernel = wheel_coefficients(dt, J, damping)
    bad = ((dt <= 0).any() | (J <= 0).any() | (damping < 0).any()) | ~torch.isfinite(x0).all(-1)
    n = field(geometry, "normal", (4, 3), [0., 0., 1.])
    axis = field(geometry, "axle", (2, 3), [0., 1., 0.])
    bad = bad | (n.norm(dim=-1) < 1e-6).any((-2,-1)) | (axis.norm(dim=-1) < 1e-6).any((-2,-1))
    n, axis = normalize(n, dim=-1), normalize(axis, dim=-1)
    hub_v = field(geometry, "hub_velocity", (2, 3), state[:, None, 3:6])
    omega = field(geometry, "carrier_omega", (2, 3), 0.)
    carrier_tau = J * field(geometry, "carrier_acc", (2,), 0.)
    p = tensor(candidates)
    if p.ndim == 4:
        p = p.unsqueeze(2).expand(*case, 4, 3).clone()
        displacement = hub_v * dt[:, None, :] * wheels[..., None]
        p[..., 2:, :] += displacement.cumsum(2) - displacement
    else:
        p = p.expand(*case, 4, 3)
    hub = field(geometry, "hub", (2, 3), p[..., 2:, :] + n[..., 2:, :] * .07)
    r = p[..., 2:, :] - hub
    arm = torch.linalg.cross(axis, r)
    rear_n = n[..., 2:, :]
    tang = arm - (arm * rear_n).sum(-1, keepdim=True) * rear_n
    length = tang.norm(dim=-1)
    bad = bad | ((length < 1e-5) & wheels).any((-2, -1))
    roll = normalize(tang, dim=-1)
    side = torch.linalg.cross(rear_n, roll)
    ground_v = hub_v + torch.linalg.cross(omega, r)
    U = (ground_v * roll).sum(-1)
    desired_f = mass * (field(reference, "acc", (3,), 0.) + state.new_tensor([0., 0., 9.81]))
    desired_m = field(reference, "moment", (3,), 0.)
    jac = field(geometry, "jacobian", (4, 3, 3), 0.) if "jacobian" in geometry else None
    bias = field(geometry, "bias", (4, 3), 0.)
    time = dt.cumsum(0) - dt
    c = x0[..., None, :3] + time * x0[..., None, 3:6]
    spin = x0[..., None, 9:11].expand(*case, 2)

    # Normalize torques by a 0.3 m lever, and rolling residuals by the
    # velocity increment from one newton of tangential wheel force.
    fb = torch.eye(3, device=state.device, dtype=state.dtype).repeat(1, 4).expand(*case, 3, 12)
    wheel_basis = torch.eye(2, 4, device=state.device, dtype=state.dtype).roll(2, -1)
    scale = 2. / .07
    roll_rows = (arm.unsqueeze(-2) * wheel_basis[..., None]).flatten(-2) * scale
    if static:
        # Static means no spin acceleration or imposed rolling velocity.
        roll_rhs = torch.zeros_like(U)
    contact_mask = active.expand_as(p).flatten(-2).unsqueeze(-2)
    # Parallel Jacobi sweeps relinearize arms and wheel rates. Each regularized
    # fit is centered on neighboring loads from the previous sweep.
    prior = torch.zeros_like(p)
    for _ in range(1 if static else 2):
        moments = _skew(p - c.unsqueeze(-2)).transpose(-3, -2).flatten(-2)
        if not static:
            target_spin = -U / length.clamp_min(1e-6)
            roll_rhs = ((target_spin - alpha * spin) / gain + carrier_tau) * scale
        A = torch.cat((fb, moments / .30, roll_rows), -2) * contact_mask
        rhs = torch.cat((desired_f, desired_m / .30, roll_rhs * wheels), -1)
        inverse, failed = _allocator(A, 1e-3 if static else .035, cpu_reference)
        bad = bad | failed
        f = prior
        for _ in range(3 if static else 2):
            err = rhs[..., None] - A @ f.flatten(-2).unsqueeze(-1)
            f = f + (inverse @ err).reshape_as(f)
            normal = (f * n).sum(-1, keepdim=True)
            tangent = f - n * normal
            # Project onto the whole cone. Keeping the original normal load
            # would leave a touching wheel unable to spin up. On the boundary
            # minimize (z - normal)^2 + 3 (mu*z - radius)^2 with z >= 0.
            radius = tangent.norm(dim=-1, keepdim=True)
            boundary = (normal + 3. * mu * radius) / (1. + 3. * mu ** 2)
            fn = torch.where(radius <= mu * normal, normal, boundary.clamp_min(0.))
            ratio = (mu * fn / radius.clamp_min(1e-8)).clamp_max(1.)
            f = (fn * n + tangent * ratio) * active
            if jac is not None:
                inc = -(jac.transpose(-1, -2) @ f[..., None]).squeeze(-1)
                ratio = (torque_limit - bias * inc.sign()) / inc.abs().clamp_min(1e-8)
                f = f * ratio.amin(-1, keepdim=True).clamp(0., 1.)
        trace, F, M = integrate(x0, f, p, arm, dt, alpha, gain, kernel, carrier_tau, mass)
        c, spin = trace[..., :-1, :3], trace[..., :-1, 9:11]
        prior = .5 * (torch.cat((f[:, :, :1], f[:, :, :-1]), 2)
                      + torch.cat((f[:, :, 1:], f[:, :, -1:]), 2)) * active

    err_f, err_m = F - desired_f, M - desired_m
    residual = torch.cat((err_f, err_m), -1)
    velocity = ground_v + trace[..., 1:, 9:11, None] * arm
    slip = torch.stack(((velocity * roll).sum(-1), (velocity * side).sum(-1)), -1) * wheels[..., None]
    fn = (n * f).sum(-1, keepdim=True)
    friction_error = ((f - n * fn).norm(dim=-1) - mu * fn.squeeze(-1)).amax((-2, -1))
    torque = None if jac is None else bias - (jac.transpose(-1,-2) @ f[...,None]).squeeze(-1)
    torque_error = state.new_zeros((B,K)) if torque is None else torque.abs().amax((-3,-2,-1)) - torque_limit
    roll_error = slip[...,0].abs().amax((-2,-1))
    side_error = slip[...,1].abs().amax((-2,-1))
    violation = {
        "force_n": err_f.norm(dim=-1).amax(-1) - limits.get("force_tol", .002 if static else 40.),
        "moment_nm": err_m.norm(dim=-1).amax(-1) - limits.get("moment_tol", .002 if static else 18.),
        "roll_mps": roll_error - limits.get("roll_tol", 1e-4 if static else .12),
        "side_mps": side_error - limits.get("side_tol", 1e-4 if static else .15),
        "torque_nm": torque_error - 1e-4, "friction_n": friction_error - 1e-4,
    }
    violation = {key: val.relu() for key, val in violation.items()}
    bad = bad | ~torch.isfinite(trace).all((-2, -1)) | ~torch.isfinite(slip).all((-3, -2, -1))
    reachable = torch.as_tensor(geometry.get("reachable", True), device=state.device, dtype=torch.bool)
    code = (~support.any(-1)).any(-1).long() * NO_SUPPORT | (~reachable).long() * UNREACHABLE
    for key, flag in zip(violation, (WRENCH, WRENCH, ROLL, SLIDE, TORQUE, CONE)):
        code |= (violation[key] > 0).long() * flag
    code |= bad.long() * NUMERIC
    weight = mass * 9.81
    change = f.diff(dim=2).square().sum((-3,-2,-1)) / max(H-1, 1)
    costs = dict(force=(err_f / weight).square().sum(-1).mean(-1),
                 moment=(err_m / (.3 * weight)).square().sum(-1).mean(-1),
                 smooth=.01 * change / (weight * weight),
                 load=.001 * (f / weight).square().sum((-2,-1)).mean(-1),
                 rolling=(slip / .2).square().mean((-3,-2,-1)))
    cost = sum(costs.values()).masked_fill(code != 0, torch.inf)
    return ForcePlan(f, trace, code == 0, cost, code, residual, p, slip, torque, costs,
                     violation, torch.stack(tuple(violation.values())).amax(0))
