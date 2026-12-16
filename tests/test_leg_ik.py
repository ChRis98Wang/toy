"""Geometric and gradient checks for the T1 world-frame leg reference."""

import mujoco
import numpy as np
import torch

from t1 import leg_ik, robot
from t1.eth.rotations import so3_exp


def test_world_sole_round_trip_and_candidate_batch():
    rng = torch.Generator().manual_seed(189)
    p = torch.randn(8, 1, 3, generator=rng)
    R = so3_exp(torch.randn(8, 1, 3, generator=rng))
    joints = torch.tensor(robot.QPOS0[7:]) + .08 * torch.randn(8, 49, 14, generator=rng)
    targets = robot.feet(p, R, joints)
    q, valid, error = leg_ik.solve(p, R, targets)
    assert valid.shape == (8, 49, 4) and valid.all()
    assert error.max() < 1e-6
    torch.testing.assert_close(q.flatten(-2), joints[..., list(robot.ACTUATED_INDICES)],
                               atol=1e-5, rtol=1e-5)


def test_lateral_step_maintains_height_with_mujoco_fk():
    model = mujoco.MjModel.from_xml_string(robot.robot_xml())
    data = mujoco.MjData(model)
    data.qpos[:] = robot.QPOS0
    p = torch.from_numpy(data.qpos[:3])
    R = torch.eye(3, dtype=p.dtype)
    target = robot.feet(p, R, torch.from_numpy(data.qpos[7:]))
    target[:, 1] += target.new_tensor([.075, -.075, .075, -.075])
    q, valid, _ = leg_ik.solve(p, R, target)
    assert valid.all()
    data.qpos[7:][list(robot.ACTUATED_INDICES)] = q.flatten().numpy()
    mujoco.mj_forward(model, data)
    actual = np.stack([data.site(name).xpos for name in robot.FOOT_SITES])
    actual[:, 2] -= robot.RADII
    np.testing.assert_allclose(actual, target.numpy(), atol=1e-7, rtol=0.)


def test_rejected_legs_do_not_poison_gradients():
    p = torch.tensor(robot.QPOS0[:3], requires_grad=True)
    R = torch.eye(3, requires_grad=True)
    targets = robot.feet(p, R, torch.tensor(robot.QPOS0[7:])).detach()
    targets[0] = p.detach() + torch.tensor(robot._HIP_OFFSETS[0])
    targets[0, 2] -= robot.RADII[0]  # centre at hip axis, atan2(0, 0)
    targets[1, 0] += 1.  # beyond extension
    targets[2, 1] = float("nan")  # blocked planner target
    targets.requires_grad_()
    q, valid, error = leg_ik.solve(p, R, targets)
    assert valid.tolist() == [False, False, False, True]
    lo, hi = leg_ik.limits(q)
    assert ((lo <= q) & (q <= hi)).all() and torch.isfinite(error).all()
    grads = torch.autograd.grad(q.sum() + error.sum(), (p, R, targets))
    assert all(torch.isfinite(g).all() for g in grads)
    assert grads[-1][3].norm() > 0


def test_joint_limit_rejects_otherwise_reachable_target():
    p = torch.tensor(robot.QPOS0[:3])
    R = torch.eye(3)
    joints = torch.tensor(robot.QPOS0[7:])
    _, hi = leg_ik.limits(p)
    joints[0] = hi[0, 0] + .03
    q, valid, error = leg_ik.solve(p, R, robot.feet(p, R, joints))
    assert valid.tolist() == [False, True, True, True]
    assert q[0, 0] == hi[0, 0] and error[0] > .001


def test_fk_ik_derivatives_wrt_base_and_sole():
    p = torch.tensor(robot.QPOS0[:3], dtype=torch.float64)
    angles = p.new_tensor([.04, -.10, .22])
    feet = robot.feet(p, so3_exp(angles), p.new_tensor(robot.QPOS0[7:]))

    def angles_for(base, rotation, targets):
        return leg_ik.solve(base, so3_exp(rotation), targets)[0]

    args = (p.requires_grad_(), angles.requires_grad_(), feet.requires_grad_())
    assert torch.autograd.gradcheck(angles_for, args)
