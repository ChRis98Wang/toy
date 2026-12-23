"""Regression checks for the live viewer, without opening a window."""

import json

import mujoco
import numpy as np
import torch

from t1.eth.rotations import yaw_mat
from t1.learner import Learner
from t1.sim import Simulator
from t1.task import Task
from tools.overlay import Layers, physics_panel, proprio_panel, scene_layers
from tools.probes import BODIES, PlaySimulator, PlayTask, predict
from tools.sim_play import options


def test_viewer_matches_actor_and_warp():
    torch.set_num_threads(2)
    torch.manual_seed(24)
    task = PlayTask()
    env = PlaySimulator(task, 0.5)
    plain = Simulator(Task(), 1, "cpu")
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
        assert f.obs.shape == (56,) and f.scan.shape == (4, 9, 9)
        np.testing.assert_array_equal(f.obs, inputs[i][0][0].numpy())
        np.testing.assert_array_equal(f.scan.ravel(), inputs[i][1][0, :-16].numpy())
        expected = task.feet(s)[0, :, :2] + torch.tensor([0.02, -0.03]) @ yaw_mat(s[1])[0, :2, :2].T
        np.testing.assert_allclose(f.fpm[:, :2], expected.numpy(), atol=1e-6)
        heading = yaw_mat(s[1])[0, :2, :2]
        xy = inputs[i][1][0, -16:-8].reshape(4, 2)
        delta = inputs[i][1][0, -8:].reshape(4, 2)
        torch.testing.assert_close(xy, (expected - s[0][0, :2]) @ heading)
        plan = task.aim(s[0], s[1], env.phase, env.held)
        target, valid = plan[..., :2], plan[..., 2] > 0
        torch.testing.assert_close((xy + delta)[valid[0]], ((target[0] - s[0][0, :2]) @ heading)[valid[0]])
        h = s[0][0, 2].item() - 0.4 - f.xyz[:, :, 2]
        np.testing.assert_allclose(h, f.scan.reshape(4, 81), atol=1e-6)
        assert np.isclose(np.linalg.norm(f.xyz[0, 0, :2] - f.xyz[0, 1, :2]), 0.025)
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
    assert 324 + 4 * 4 + 13 * 2 + 2 <= scene.ngeom < 500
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


def test_waypoint_matches_task_gate_and_strict_collision_priority():
    from qyro_t1.contacts import ToyContacts
    from tools.overlay import GOAL_HALF_WIDTH as w, GOAL_X as x, waypoint_status

    task = Task(toys=0)
    p = torch.tensor([[x, 0, 0.4], [x + .01, w, .4], [x + .01, -w - .01, .4], [x + .01, 0, .4]])
    q = task.home.expand(4, -1)
    s = (p, torch.eye(3).expand(4, -1, -1), torch.zeros_like(p), torch.zeros_like(p), q, torch.zeros_like(q))
    a, c = torch.zeros(4, 12), torch.ones(4, 4)
    reward, done, _, info = task.reward(s, s, a, a, torch.zeros(4), c, c)
    assert info["goal"].tolist() == [False, True, False, True]
    contacts = ToyContacts(4, "cpu", 0.5)
    contacts.first[3] = 1
    contacts.terminate(reward, done, info)
    status = [waypoint_status(pos, goal) for pos, goal in zip(p, info["goal"])]
    assert [wp["reached"] for wp in status] == [False, True, False, False]
    assert status[3]["remaining_x_m"] == 0
    assert np.isclose(waypoint_status([1.0, 0.3])["remaining_x_m"], 2.12)
    json.dumps(status, allow_nan=False)


def test_foot_scan_toggle_keeps_contact_layers_independent():
    layers = Layers(options([]))
    assert layers.grid and layers.fpm
    layers.key(ord("F"))
    assert not layers.grid and not layers.fpm and layers.bodies and layers.forces
    layers.key(ord("F"))
    assert layers.grid and layers.fpm
    hidden = Layers(options(["--no-fpm"]))
    assert not hidden.grid and not hidden.fpm
    visible = Layers(options(["--clean", "--fpm"]))
    assert visible.grid and visible.fpm and not visible.bodies


def test_waypoint_overlay_toggle_and_capacity():
    from tools.overlay import GOAL_HALF_WIDTH, GOAL_X, draw_waypoint

    layers = Layers(options(["--clean"]))
    assert layers.waypoint and not layers.fpm
    layers.key(ord("W"))
    assert not layers.waypoint
    assert not Layers(options(["--no-waypoint"])).waypoint
    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    scene = mujoco.MjvScene(model, maxgeom=32)
    pos = np.array([0.3, 0.1, 0.4])
    draw_waypoint(scene, pos)
    np.testing.assert_allclose(scene.geoms[0].pos[:2], [GOAL_X, 0])
    assert np.isclose(scene.geoms[0].size[1], GOAL_HALF_WIDTH)
    assert "GOAL" in [g.label for g in scene.geoms[:scene.ngeom]]
    arrow = scene.geoms[scene.ngeom - 1]
    assert arrow.type == mujoco.mjtGeom.mjGEOM_ARROW
    assert arrow.mat.reshape(3, 3)[1, 2] < 0
    scene.ngeom = 0
    draw_waypoint(scene, [GOAL_X + 0.01, 0, 0.4], reached=True)
    assert "REACHED" in [g.label for g in scene.geoms[:scene.ngeom]]
    tiny = mujoco.MjvScene(model, maxgeom=1)
    draw_waypoint(tiny, pos)
    assert tiny.ngeom == 1


def test_headless_uses_legacy_contact_override_and_terminal_pose(capsys):
    from tools.sim_play import run
    run(options(["--headless", "--reference", "--toys", "0", "--steps", "2",
                 "--gait", "trot-precision", "--firm-floor"]))
    stats = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert stats["contact_cone"] == "elliptic" and stats["firm_floor"] and stats["steps"] == 2
    assert stats["floor_mu"] == 1.0
    assert set(stats["max_floor_penetration_mm"]) == {"FL", "FR", "RL", "RR"}
    assert max(stats["max_floor_penetration_mm"].values()) > 0.
