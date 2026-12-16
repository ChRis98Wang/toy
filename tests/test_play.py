"""Regression checks for the live viewer, without opening a window."""

import json

import mujoco
import numpy as np
import pytest
import torch

from t1.eth.rotations import yaw_mat
from t1.learner import Learner
from t1.sim import Simulator
from t1.task import Task
from tools.overlay import Layers, physics_panel, proprio_panel, scene_layers
from tools.probes import BODIES, PlaySimulator, PlayTask, predict
from tools.sim_play import options


@pytest.mark.parametrize("side", [5, 9])
def test_viewer_matches_actor_and_warp(side):
    torch.set_num_threads(2)
    torch.manual_seed(24)
    task = PlayTask(precision=side == 9)
    n = 4 * side**2
    env = PlaySimulator(task, 0.5)
    plain = Simulator(Task(precision=side == 9), 1, "cpu")
    plain.phase.copy_(env.phase)
    agent = Learner(task, "cpu", 32)
    # Stress the conversion from yaw-local offsets to world XY.
    for e in (env, plain):
        e.qpos[0, :2] = torch.tensor([0.4, 0.01])
        e.qpos[0, 3:7] = torch.tensor([0.8, 0.0, 0.0, 0.6])
    with torch.no_grad():
        agent.fpm.net[-1].bias[:] = torch.tensor([0.02, -0.03] * 4)
    inputs = []
    hook = agent.policy.register_forward_pre_hook(lambda m, args: inputs.append(args))
    for i in range(8):
        s = env.state()
        a, f = predict(env, agent, s)
        assert f.obs.shape == (54,) and f.scan.shape == (4, side, side)
        np.testing.assert_array_equal(f.obs, inputs[i][0][0].numpy())
        np.testing.assert_array_equal(f.scan.ravel(), inputs[i][1][0, :n].numpy())
        expected = task.feet(s)[0, :, :2] + torch.tensor([0.02, -0.03]) @ yaw_mat(s[1])[0, :2, :2].T
        np.testing.assert_allclose(f.fpm[:, :2], expected.numpy(), atol=1e-6)
        heading = yaw_mat(s[1])[0, :2, :2]
        xy = inputs[i][1][0, n:n+8].reshape(4, 2)
        delta = inputs[i][1][0, n+8:].reshape(4, 2)
        torch.testing.assert_close(xy, (expected - s[0][0, :2]) @ heading)
        if task.precision:
            plan = task.aim(s[0], s[1], env.phase, env.held)
            target, valid = plan[..., :2], plan[..., 2] > 0
        else:
            target, valid = task.safe_target(s[0], s[1])
        torch.testing.assert_close((xy + delta)[valid[0]], ((target[0] - s[0][0, :2]) @ heading)[valid[0]])
        h = s[0][0, 2].item() - 0.4 - f.xyz[:, :, 2]
        np.testing.assert_allclose(h, f.scan.reshape(4, side**2), atol=1e-6)
        assert np.isclose(np.linalg.norm(f.xyz[0, 0, :2] - f.xyz[0, 1, :2]), .2 / (side - 1))
        row, info = env.step(a)
        check, info2 = plain.step(a)
        f.finish(env, row)
        torch.testing.assert_close(info["qpos"], info2["qpos"])
        np.testing.assert_allclose(f.measured, check["forces"][0].numpy(), atol=1e-5)
        assert f.predicted.shape == f.measured.shape == (13, 3)
        assert np.isfinite(f.measured_point).all()
        assert f.errors[0] == (f.predicted_state[0] - row["next_s"][0]).norm().item()
        json.dumps(f.report(), allow_nan=False)
    hook.remove()
    layers = Layers(options([]))
    layers.sample(f)
    scene = mujoco.MjvScene(env.model, maxgeom=500)
    scene_layers(scene, f, layers)
    assert n + 4 * 4 + 13 * 2 + 2 <= scene.ngeom < 500
    for i in range(len(BODIES)):
        assert layers.body == i
        assert physics_panel(f, layers).size == (350, 490)
        layers.key(ord("]"))
    assert layers.body == 0
    assert proprio_panel(f).size == (350, 490)
    for digit in "1234":
        layers.key(ord(digit))
    scene.ngeom = 0
    scene_layers(scene, f, layers)
    assert scene.ngeom == 0
    a, f = predict(env, None, env.state())
    assert a.count_nonzero() == 0 and f.predicted is None and f.xyz is None
