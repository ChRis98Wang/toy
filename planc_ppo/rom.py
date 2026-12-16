"""World-frame T1 centroidal dynamics with implicit passive axle damping.

The 11-state vector is [CoM, CoM velocity, angular momentum about CoM, wheel rates].
Geometry and loads are explicit inputs. Wheel bearing reactions are internal.
"""
import torch

MASS = 16.190977
INERTIA = (0.0008370009710398404, 0.000842)
DAMPING = 0.5


def step(x, force, contact, hub, axle, free_moment=None, carrier_acc=None,
         dt=.002, mass=MASS, inertia=INERTIA, damping=DAMPING):
    """One semi-implicit step. Supports arbitrary leading batch dimensions.

    Legs in FL, FR, RL, RR order. Forces and contact points [...,4,3].
    Hubs and unit axle vectors [...,2,3]. Optional carrier_acc [...,2] is
    absolute carrier acceleration projected onto each wheel's spin axis.
    """
    J = torch.as_tensor(inertia, dtype=x.dtype, device=x.device)
    b = torch.as_tensor(damping, dtype=x.dtype, device=x.device)
    ext = torch.linalg.cross(contact - x[..., None, :3], force)
    rear = torch.linalg.cross(contact[..., 2:, :] - hub, force[..., 2:, :])
    if free_moment is not None:
        ext = ext + free_moment
        rear = rear + free_moment[..., 2:, :]
    spin_tau = (rear * axle).sum(-1)
    if carrier_acc is not None:
        spin_tau = spin_tau - J * carrier_acc
    w = (J * x[..., 9:11] + dt * spin_tau) / (J + dt * b)
    v = x[..., 3:6] + dt * (force.sum(-2) / mass + x.new_tensor((0., 0., -9.81)))
    return torch.cat((x[..., :3] + dt * v, v, x[..., 6:9] + dt * ext.sum(-2), w), -1)


def integrate(initial, forces, points, arms, dt, alpha, gain, wheel_kernel,
              carrier_torque, mass):
    """Integrate all nodes of each candidate in parallel, returning the full trace.

    The exact discrete recurrence for the passive wheel is w_i = a_i w_{i-1}
    + g_i tau_i. Its causal kernel is given by wheel_coefficients below.
    """
    x = initial.unsqueeze(-2)
    total = forces.sum(-2)
    dv = (total / mass + forces.new_tensor((0., 0., -9.81))) * dt
    vel = x[..., 3:6] + dv.cumsum(-2)
    com = x[..., :3] + (vel * dt).cumsum(-2)
    before = torch.cat((x[..., :3], com[..., :-1, :]), -2)
    moment = torch.linalg.cross(points - before.unsqueeze(-2), forces).sum(-2)
    momentum = x[..., 6:9] + (moment * dt).cumsum(-2)
    tau = (arms * forces[..., 2:, :]).sum(-1) - carrier_torque
    spin = alpha.cumprod(-2) * x[..., 9:11] + torch.einsum("wij,...jw->...iw", wheel_kernel, gain * tau)
    trajectory = torch.cat((com, vel, momentum, spin), -1)
    return torch.cat((x, trajectory), -2), total, moment


def wheel_coefficients(dt, inertia, damping):
    """Build the two causal implicit-damping kernels once for H time steps."""
    denom = inertia + dt * damping
    alpha, gain = inertia / denom, dt / denom
    log_product = alpha.log().cumsum(0).T
    ratio = log_product[..., :, None] - log_product[..., None, :]
    # Never exponentiate the upper triangle: long horizons can overflow.
    return alpha, gain, torch.tril(ratio.clamp_max(0.).exp())
