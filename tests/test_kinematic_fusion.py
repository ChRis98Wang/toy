"""Batched forward kinematics must preserve the original contact features and VJPs."""

import pytest
import torch

from t1 import robot
from t1.task import Task
from t1.wheel_dynamics import wheel_inputs
from t1.eth.rotations import yaw_mat


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("batch", [(), (11,), (3, 7)])
def test_packed_kinematics_matches_per_link(monkeypatch, device, batch):
    gen = torch.Generator().manual_seed(783)
    p, R, q = (torch.randn(*batch, *shape, generator=gen).to(device).requires_grad_()
               for shape in ((3,), (3, 3), (14,)))
    monkeypatch.setenv("TOY_FUSED_WM", "0")
    reference = robot.kinematics(p, R, q)
    monkeypatch.setenv("TOY_FUSED_WM", "1")
    packed = robot._packed_kinematics(p, R, q, robot._geometry(q.device, q.dtype))
    cot = tuple(torch.randn(v.shape, generator=gen).to(device) for v in reference)
    torch.testing.assert_close(packed, reference, atol=2e-6, rtol=2e-6)
    expected = torch.autograd.grad(reference, (p, R, q), cot)
    actual = torch.autograd.grad(packed, (p, R, q), cot)
    torch.testing.assert_close(actual, expected, atol=8e-6, rtol=2e-5)


def test_packed_wheel_features_and_spin_order():
    task = Task(toys=8)
    angle = torch.tensor([.1, -.5, .6])
    c, s = angle.cos(), angle.sin()
    z = torch.zeros_like(angle)
    R = torch.stack((c, -s, z, s, c, z, z, z, z + 1.), -1).reshape(-1, 3, 3)
    p = torch.tensor([[.9, 0., .4]]).expand(3, 3)
    q = task.home.expand(3, 14)
    qd = torch.arange(42.).reshape_as(q)
    state = p, R, p, 0. * p, q, qd
    soles, _, org, ax = robot._packed_kinematics(p, R, q, robot._geometry(q.device, q.dtype))
    heading = yaw_mat(R)
    features, g = wheel_inputs(task, state, soles, org, ax, heading)
    torch.testing.assert_close(g["speed"], qd[:, (9, 13)])
    torch.testing.assert_close(g["axle"], ax[:, (9, 13)])
    expected = torch.cat((g["gap"].clamp(-.10, .30).flatten(-2),
                          (g["normal"].flatten(-3, -2) @ heading).flatten(-2),
                          (g["velocity"].flatten(-3, -2) @ heading).flatten(-2)), -1)
    torch.testing.assert_close(features[:, :expected.shape[-1]], expected)
