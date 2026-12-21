"""WM-only episode features, separate from the actor and its sensor model."""

import numpy as np
import torch


N_ACT = 12
PD_DIM = 5 * N_ACT


def physics_dim(n_links):
    # PD, per-link mass/inertia/XYZ, payload, three passive terms per leg
    # joint, restitution, two effective axle inertias, friction and rolling.
    return PD_DIM + 5 * n_links + 1 + 3 * N_ACT + 1 + 4


PHYSICS_DIM = physics_dim(17)  # T1 excludes the world body.
ENCODER_DIM = PHYSICS_DIM - 2 * N_ACT


def torque_limits(model, device):
    """Static intersection of actuator and joint clamps for T1's unit transmissions."""
    joints = model.actuator_trnid[:, 0]
    if (len(joints) != N_ACT or len(set(joints)) != N_ACT or np.any(joints < 0)
            or not np.all(model.actuator_gear[:, 0] == 1)):
        raise ValueError("PD conditioning requires 12 separate unit-ratio joint actuators")
    unlimited = np.array([-1.e6, 1.e6])
    motor = np.where(model.actuator_forcelimited[:, None], model.actuator_forcerange, unlimited)
    joint = np.where(model.jnt_actfrclimited[joints, None], model.jnt_actfrcrange[joints], unlimited)
    low = np.maximum(motor[:, 0], joint[:, 0])
    high = np.minimum(motor[:, 1], joint[:, 1])
    if not np.all(low < high):
        raise ValueError("Invalid T1 actuator or joint torque bounds")
    return torch.tensor(np.concatenate((low, high)), dtype=torch.float32, device=device)


def pack_context(*, kp, kd, offset, limits, mass, inertia, com, payload, passive, restitution, wheel):
    """Pack equivalent gains and fixed episode features. Leading dimensions are lanes.

    The first five blocks of 12 use SI units (Kp, Kd, rad, lower/upper Nm).
    Remaining values are scaled for the encoder. Link ratios exclude added
    payload. Passive fields are normalized damping, armature and friction loss
    changes from their defaults. No future impulses or sensor signals enter.
    """
    result = torch.cat((
        kp, kd, offset, limits.expand(*kp.shape[:-1], 2 * N_ACT),
        (mass - 1.) * 5., (inertia - 1.) * 5., com.flatten(-2) / .01,
        payload[..., None], *passive, restitution[..., None] / .5,
        (wheel[..., :2] - 1.) * 5., (wheel[..., 2:3] - 1.) / 2., wheel[..., 3:4] / .001,
    ), dim=-1)
    if result.shape[-1] != physics_dim(mass.shape[-1]):
        raise ValueError("Incorrect WM physics context layout")
    return result


def encoder_inputs(context):
    """Scale servo gains by nominal T1 values and omit constant torque limits."""
    return torch.cat((
        context[..., :12] / 80. - 1., context[..., 12:24] / 4. - 1.,
        context[..., 24:36] / .01, context[..., PD_DIM:],
    ), dim=-1)
