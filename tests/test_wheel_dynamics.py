"""Physics, loss routing and differentiability of passive rear wheel contacts."""
import mujoco
import numpy as np
import pytest
import torch

from t1 import robot, wheel_dynamics as wd
from t1.contact_cost import imagined_cost
from t1.course import Toy
from t1.learner import Learner
from t1.task import Task
from t1.wheel_geometry import WheelGeometry


def rig(*, speed=0., vx=.21, vz=0., wall=False):
    task = Task(toys=0)
    p = torch.tensor([[0., 0., .40]])
    qd = torch.zeros(1, 14)
    qd[:, (9, 13)] = speed
    s = p, torch.eye(3)[None], torch.tensor([[vx, 0., vz]]), p * 0, task.home[None], qd
    rear = task.feet(s)[0, 2]
    if wall:
        task.wheel_geometry = WheelGeometry([Toy("box", float(rear[0]) + .11, float(rear[1]),
                                                 .04, .04, .12, "")], "cpu")
    return task, s, task.wm_inputs(s)[1]["wheel"]


def solve(g, params=None):
    if params is None:
        params = torch.zeros(1, 2, 5, 4)
    return wd.solve_wheels(g, params, torch.zeros(1, 2, 4), .020, 100.)


def test_velocity_uses_material_point_and_all_parent_joints():
    m = mujoco.MjModel.from_xml_string(robot.robot_xml())
    d = mujoco.MjData(m)
    rng = np.random.default_rng(51)
    for _ in range(4):
        d.qpos[:] = robot.QPOS0
        d.qpos[3:7] = rng.normal(size=4)
        d.qpos[3:7] /= np.linalg.norm(d.qpos[3:7])
        d.qpos[7:] += rng.normal(0., .18, size=14)
        d.qvel[:] = rng.normal(size=m.nv)
        mujoco.mj_forward(m, d)
        R = torch.from_numpy(d.body("BASELINK").xmat.reshape(3, 3))
        p, q = torch.from_numpy(d.qpos[:3]), torch.from_numpy(d.qpos[7:])
        v, w, qd = map(torch.from_numpy, (d.qvel[:3], d.qvel[3:6], d.qvel[6:]))
        feet, _, org, ax = robot.kinematics(p, R, q)
        points = feet[2:, None, :] + torch.from_numpy(rng.normal(0., .04, size=(2, 5, 3)))
        vel, jac = wd.point_velocity((p, R, v, R @ w, q, qd), org, ax, points)
        for i in range(2):
            body = m.body(robot.FOOT_BODIES[2 + i]).id
            for k in range(5):
                J = np.zeros((3, m.nv))
                mujoco.mj_jac(m, d, J, None, points[i, k].numpy(), body)
                np.testing.assert_allclose(vel[i, k], J @ d.qvel, atol=1e-8)
                np.testing.assert_allclose(jac[i, k], J[:, 6 + robot.WHEEL_INDICES[i]], atol=1e-8)


def test_rolling_sign_no_slip_reverse_and_unloaded_decay():
    _, _, g = rig(speed=3.)
    assert g["velocity"][..., 0, :].abs().max() < 1e-6
    assert solve(dict(g, damping=0.))["traction"].abs().max() < 1e-4
    _, _, g = rig()
    w = solve(g)
    assert (w["force"][..., 0, 0] < 0).all() and (w["speed"] > 0).all()
    assert not w["force"][..., 1:, :].any() and not w["hit"].any()
    reverse = solve(dict(g, velocity=-g["velocity"]))
    torch.testing.assert_close(reverse["speed"], -w["speed"])
    speed = torch.tensor([[5., -3.]])
    air = solve(dict(g, gap=torch.ones_like(g["gap"]), speed=speed))
    decay = g["inertia"] / (g["inertia"] + .004 * g["damping"])
    torch.testing.assert_close(air["speed"], speed * decay**5, atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(air["angle"], .004 * speed * sum(decay**i for i in range(1, 6)))


def test_saturated_floor_and_wall_friction_cannot_inject_energy():
    _, _, g = rig(vx=.20, vz=-.25, wall=True)
    assert g["gap"][0, 0, [0, 3]].abs().max() < 1e-6
    params = torch.zeros(1, 2, 5, 4)
    # Target 120 N floor, 40 N riser. Clipping only after an unconstrained
    # solve would overshoot 10 rad/s and add energy at the floor.
    gate, reference = wd.pressure_reference(g, .020, 100.)
    scale = (.5 * gate * reference)[0, 0, [0, 3]]
    params[0, 0, [0, 3], 1] = torch.expm1(torch.tensor([120., 40.]) / scale).log()
    g = dict(g, mu=torch.ones_like(g["mu"]))
    w = solve(g, params)
    assert w["speed"][0, 0].item() == pytest.approx(2.22, abs=.06)
    assert w["force"][0, 0, 0, 2].item() == pytest.approx(120., abs=1e-3)
    assert w["force"][0, 0, 3, 0].item() == pytest.approx(-40., abs=1e-3)
    assert ((w["traction"] * w["end_slip"]).sum(-1) <= 1e-5).all()
    normal = (g["normal"] * w["force"]).sum(-1)
    assert (w["traction"].norm(dim=-1) <= g["mu"] * normal + 1e-5).all()
    # Independent substep integration using the returned saturated moment.
    speed = g["speed"]
    for _ in range(5):
        speed = (g["inertia"] * speed + .004 * w["torque"]) / (g["inertia"] + .004 * g["damping"])
    torch.testing.assert_close(speed, w["speed"], atol=1e-5, rtol=1e-5)


def test_implicit_root_derivatives_and_head_supervision():
    task, s, g = rig(wall=True, vx=.09, vz=-.03)
    g = {k: v.double() if torch.is_tensor(v) else v for k, v in g.items()}
    p = torch.zeros(1, 2, 5, 4, dtype=torch.double, requires_grad=True)
    def spin(x):
        return solve(g, x)["speed"].sum()
    assert torch.autograd.gradcheck(spin, (p,), fast_mode=True)
    grad, = torch.autograd.grad(spin(p), p)
    assert grad[0, 0, [0, 3], 1].abs().min() > 1e-4
    agent = Learner(task, "cpu", hidden=16)
    tf, geo = task.wm_inputs(s)
    action = torch.zeros(1, 12)
    next_s, _, total, _, w = agent.wm.step_full(s, tf, action, action, torch.zeros(1), geo, True)
    torch.testing.assert_close(total[:, 2:4], w["force"].sum(-2))
    torch.testing.assert_close(next_s[5][:, (9, 13)], w["speed"])
    torch.testing.assert_close(next_s[4][:, (9, 13)], w["angle"])
    toy = w["force"][..., 1:, :].detach().clone()
    all_faces = toy.clone()
    all_faces[..., 0, :] += w["force"][..., 0, :].detach()
    def error():
        return wd.wheel_supervision(w, all_faces, toy, w["hit"] > .5, 100.)[0]
    assert error().item() < 1e-10
    # Identical net force. Equal opposite perturbations must not cancel in loss.
    toy[..., 2, 0] -= 10.
    all_faces[..., 2, 0] -= 10.
    all_faces[..., 0, 0] += 10.
    assert error().item() > 1e-4


def test_contact_onset_floor_exclusion_and_sampling():
    hit = torch.zeros(1, 2, 4)
    hit[0, 0, 2] = .9
    event, active = wd.rolling_impact(hit, torch.zeros_like(hit, dtype=torch.bool))
    assert event.item() and not wd.rolling_impact(hit, active)[0].item()
    assert wd.stumble_cost(active).item() == pytest.approx(.4)
    gaps, forces = torch.zeros(1, 13), torch.zeros(1, 13, 3)
    w = dict(hit=hit, force=torch.zeros(1, 2, 5, 3))
    cost = imagined_cost(gaps, forces, 0., .02, wheel=w)[0]
    w["force"][..., 0, 2] = 200.
    forces[:, 2:4, 2] = 200.
    torch.testing.assert_close(imagined_cost(gaps, forces, 0., .02, wheel=w)[0], cost)
    w["force"][..., 3, 0] = -20.
    assert imagined_cost(gaps, forces, 0., .02, wheel=w)[0].item() > cost.item()
    flags = torch.zeros(2, 10, 2, 4, dtype=torch.bool)
    indices = torch.arange(20)
    assert wd.contact_starts(indices, flags, 8).tolist() == list(range(8))
    flags[-1, -1, 0, 2] = True
    assert wd.contact_starts(indices, flags, 8).tolist() == [0, 1, 2, 3, 4, 5, 19, 6]


def test_separate_lever_arms_act_on_the_base(monkeypatch):
    # Pure couple: a downward wall-friction contribution cancels the upward
    # support in translation. The base pitch impulse must survive.
    from t1.eth import networks

    task, s, _ = rig(wall=True)
    m = Learner(task, "cpu", hidden=16).wm
    tf, geo = task.wm_inputs(s)
    action = torch.zeros(1, 12)
    with torch.no_grad():
        # Route only the pitch moment into the pitch-rate increment.
        m.net[-1].bias[40 + 4 * 13 + 10 * m.nq + 4] = 1.
    baseline = m.step_full(s, tf, action, action, torch.zeros(1), geo)[0]
    original = networks.solve_wheels

    def couple(*args):
        w = original(*args)
        extra = torch.zeros_like(w["force"])
        extra[0, 0, 0, 2] = 20.
        extra[0, 0, 3, 2] = -20.
        w["force"] = w["force"] + extra
        return w

    monkeypatch.setattr(networks, "solve_wheels", couple)
    changed = m.step_full(s, tf, action, action, torch.zeros(1), geo)[0]
    torch.testing.assert_close(changed[2], baseline[2])
    torch.testing.assert_close(changed[3][0, 1] - baseline[3][0, 1],
                               torch.tensor(.07 * 20. / m.Q_SCALE[1]))


def test_chunking_preserves_actor_return_gradients_and_terminal_masks():
    # Uneven last chunk, with different counts of live steps in each.
    torch.manual_seed(23)
    agent = Learner(Task(toys=0), "cpu", hidden=16)
    agent.policy_batch = 3
    for m in (agent.wm, agent.critic, agent.fpm):
        m.requires_grad_(False)
    p = torch.tensor([[[0., 0., .4]]]).repeat(1, 3, 1)
    state = (p, torch.eye(3).repeat(1, 3, 1, 1), p * 0, p * 0, agent.task.home.repeat(1, 3, 1),
             torch.zeros(1, 3, 14))
    batch = dict(s=state, prev_action=torch.zeros(1, 3, 12), phase=torch.tensor([[0., .25, .5]]),
                 contact=torch.ones(1, 3, 4), remaining=torch.tensor([[.02, .3, 1.]]),
                 done=torch.zeros(1, 3, dtype=torch.bool))

    def run(size):
        torch.manual_seed(93)
        agent.imagination_microbatch = size
        x, target, mask, report = agent._actor_backward(batch)
        grads = torch.cat([p.grad.flatten() for p in agent.policy.parameters()])
        assert grads.norm() > 0 and report.pop("imagination_microbatch") == size
        return x, target, mask, report, grads

    torch.testing.assert_close(run(2), run(3), atol=3e-5, rtol=3e-5)
