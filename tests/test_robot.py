"""Keep the learned contact model aligned with the physical T1."""

import mujoco
import numpy as np
import pytest
import torch

from t1 import robot


def test_kinematics_matches_mujoco():
    model = mujoco.MjModel.from_xml_string(robot.robot_xml())
    data = mujoco.MjData(model)
    rng = np.random.default_rng(124)
    assert tuple(model.joint(i + 1).name for i in range(14)) == robot.JOINT_NAMES
    for _ in range(12):
        data.qpos[:] = robot.QPOS0
        data.qpos[:3] += rng.normal(0, 0.2, 3)
        data.qpos[3:7] = rng.normal(size=4)
        data.qpos[3:7] /= np.linalg.norm(data.qpos[3:7])
        data.qpos[7:] += rng.normal(0, 0.18, 14)
        mujoco.mj_forward(model, data)
        p = torch.from_numpy(data.qpos[:3])
        R = torch.from_numpy(data.body("BASELINK").xmat.reshape(3, 3))
        q = torch.from_numpy(data.qpos[7:]).requires_grad_()
        feet, _, origins, axes = robot.kinematics(p, R, q)
        sites = np.stack([data.site(name).xpos for name in robot.FOOT_SITES])
        sites[:, 2] -= robot.RADII
        np.testing.assert_allclose(feet.detach(), sites, atol=1e-8)
        np.testing.assert_allclose(origins.detach(), data.xanchor[1:], atol=1e-8)
        np.testing.assert_allclose(axes.detach(), data.xaxis[1:], atol=1e-8)
        _, probes, _ = robot.toy_probes(p, R, q)
        for side, leg in enumerate(("L", "R")):
            shin = data.geom(f"F{leg}_knee_0")
            tip = shin.xpos - 0.05 * shin.xmat.reshape(3, 3)[:, 2]
            np.testing.assert_allclose(probes[4 + side].detach(), tip, atol=0.001)
            np.testing.assert_allclose(
                probes[6 + side].detach(), data.geom(f"R{leg}_knee_1").xpos, atol=1e-8
            )
        feet.sum().backward()
        assert torch.isfinite(q.grad).all()
        assert (q.grad[list(robot.WHEEL_INDICES)] == 0).all()


@pytest.mark.parametrize("kd", [None, 0.0, 0.8])
def test_passive_wheel_torque(kd):
    xml = robot.robot_xml() if kd is None else robot.robot_xml(kd)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    assert model.nu == 12
    dofs = np.array(robot.WHEEL_INDICES) + 6
    data.qvel[dofs] = [2.0, -3.0]
    data.ctrl[:] = 1.0
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.qfrc_actuator[dofs], 0.0)
    np.testing.assert_allclose(data.qfrc_passive[dofs], -(0.5 if kd is None else kd) * data.qvel[dofs])
