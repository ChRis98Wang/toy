"""Per-lane deploy metadata, independent of the private MJCF and Isaac Lab."""

from types import SimpleNamespace

import numpy as np
import torch

import t1
from t1.dynamics import DeployDynamics
from t1.physics_context import ENCODER_DIM, PHYSICS_DIM, encoder_inputs, torque_limits


def _layout(monkeypatch):
    robot = SimpleNamespace(RADII=(.022, .022, .07, .07), WHEEL_INDICES=(9, 13),
                            ACTUATED_INDICES=tuple(i for i in range(14) if i not in (9, 13)))
    monkeypatch.setattr(t1, "robot", robot, raising=False)
    return robot.ACTUATED_INDICES


def synthetic_deploy(monkeypatch, paired=False):
    # The same named tensor views as the Lab PhysicsManager.
    n = 3
    actuators = np.array(_layout(monkeypatch)) + 1
    native = SimpleNamespace(
        body=lambda _: SimpleNamespace(id=1, name="BASELINK"),
        geom=lambda _: SimpleNamespace(id=0, name="floor"),
        nu=12, nbody=18, ngeom=1, geom_condim=[6], geom_priority=[1],
        geom_pos=np.zeros((1, 3)), geom_rbound=np.ones(1), opt=SimpleNamespace(timestep=.004),
        body_mass=np.ones(18), dof_Madr=np.arange(20), dof_armature=np.full(20, .1),
        dof_bodyid=np.array([1]*6 + list(range(2, 16))),
        actuator_gear=np.ones((12, 6)), actuator_trnid=np.stack((actuators, -np.ones(12, int)), -1),
        actuator_forcelimited=np.arange(12) != 0, actuator_forcerange=np.tile([-5., 9.], (12, 1)),
        jnt_actfrclimited=np.arange(15) == actuators[1], jnt_actfrcrange=np.tile([-7., 4.], (15, 1)),
    )
    defaults = dict(
        body_mass=torch.ones(18), body_ipos=torch.zeros(18, 3), body_inertia=torch.ones(18, 3),
        geom_friction=torch.ones(1, 3), geom_solref=torch.ones(1, 2),
        actuator_gainprm=torch.full((12, 10), 80.), actuator_biasprm=torch.full((12, 10), -4.),
        dof_damping=torch.zeros(20), dof_armature=torch.zeros(20), dof_frictionloss=torch.zeros(20),
    )
    sim = SimpleNamespace(
        num_envs=n, mj_model=native, mj_data=SimpleNamespace(qM=np.ones(20)),
        model=SimpleNamespace(**{k: v.expand(n, *v.shape).clone() for k, v in defaults.items()}),
        data=SimpleNamespace(qpos=torch.zeros(n, 21), xfrc_applied=torch.zeros(n, 18, 6)),
        get_default_field=defaults.__getitem__,
    )
    return DeployDynamics(sim, seed=14, paired=paired, episode_ticks=4500)


def test_context_matches_applied_physics_and_does_not_alias(monkeypatch):
    dr = synthetic_deploy(monkeypatch)
    dr.reset(torch.arange(3))
    m = dr.sim.model
    mass = m.body_mass.clone()
    with torch.inference_mode():
        x = dr.physics_context()
    assert x.shape == (3, PHYSICS_DIM)
    torch.testing.assert_close(x[:, :12], m.actuator_gainprm[..., 0])
    torch.testing.assert_close(x[:, 12:24], -m.actuator_biasprm[..., 2])
    torch.testing.assert_close(x[:, 24:36] * x[:, :12], m.actuator_biasprm[..., 0])
    assert x[0, 36:39].tolist() == [-1e6, -5., -5.]
    assert x[0, 48:51].tolist() == [1e6, 4., 9.]
    assert torch.equal(m.body_mass, mass)
    mass[:, 1] -= dr.payload
    torch.testing.assert_close(x[:, 60:77] / 5 + 1, mass[:, 1:])
    torch.testing.assert_close(x[:, 77:94] / 5 + 1, m.body_inertia[:, 1:, 0])
    torch.testing.assert_close(x[:, 94:145] * .01, m.body_ipos[:, 1:].flatten(1))
    torch.testing.assert_close(x[:, 145], dr.payload)
    torch.testing.assert_close(x[:, 146:158] * .05, m.dof_damping[:, dr.leg_dofs])
    torch.testing.assert_close(x[:, 158:170] * .002, m.dof_armature[:, dr.leg_dofs])
    torch.testing.assert_close(x[:, 170:182] * .1, m.dof_frictionloss[:, dr.leg_dofs])
    torch.testing.assert_close(x[:, 182] * .5, dr.restitution)
    wheel = dr.wheel_params()
    torch.testing.assert_close(x[:, -4:-2] / 5 + 1, wheel[:, :2])
    torch.testing.assert_close(x[:, -2] * 2 + 1, wheel[:, 2])
    torch.testing.assert_close(x[:, -1] * .001, wheel[:, 3])
    encoded = encoder_inputs(x)
    assert encoded.shape == (3, ENCODER_DIM)
    assert encoded.abs().max() < 3  # No unbounded torque sentinel passed into the MLP.
    old = x.clone()
    dr.reset(torch.tensor([1]))
    y = dr.physics_context()
    assert torch.equal(x, old) and not torch.equal(x[1], y[1])
    assert torch.equal(x[[0, 2]], y[[0, 2]])
    torch.testing.assert_close(y[:, :12], m.actuator_gainprm[..., 0])


def test_context_is_paired_and_excludes_future_disturbances(monkeypatch):
    dr = synthetic_deploy(monkeypatch, paired=True)
    dr.reset(torch.arange(3))
    x = dr.physics_context()
    assert torch.equal(x, x[0].expand_as(x))
    dr.reset(torch.tensor([0, 2]))
    dr.pulse.add_(1.)
    dr.start.add_(5)
    assert torch.equal(x, dr._read_physics(torch.arange(3)))
    assert torch.equal(x, dr.physics_context())


def _servos(idx):
    # Opposite active limits exercise both layers of MuJoCo force clamping.
    bodies = "".join(
        f'<body pos="{(i + 2) * .1} 0 0"><joint name="j{i}" actuatorfrcrange="-10 5"/>'
        '<geom type="sphere" size=".03"/></body>' for i in range(14)
    )
    motors = "".join(f'<position joint="j{i}" kp="80" kv="4" forcerange="-6 11"/>' for i in idx)
    return bodies, motors


def test_timed_pd_matches_mujoco_at_given_substep_states(monkeypatch):
    """Check the servo law and switch timing, independently of WM state prediction."""
    import mujoco
    from t1.physics_wm import Drive

    dr = synthetic_deploy(monkeypatch)
    dr.reset(torch.arange(3))
    idx = list(t1.robot.ACTUATED_INDICES)
    bodies, motors = _servos(idx)
    model = mujoco.MjModel.from_xml_string(
        f'<mujoco><worldbody>{bodies}</worldbody><actuator>{motors}</actuator></mujoco>'
    )
    data = mujoco.MjData(model)
    context = dr.physics_context()
    context[:, 36:60] = torque_limits(model, "cpu")
    q = torch.linspace(-.25, .25, 14).expand(3, -1)
    qd = torch.linspace(.25, -.10, 14).expand_as(q)
    delta = torch.linspace(-.15, .15, 12)
    target = (q[:, idx] + delta).requires_grad_()
    previous = (q[:, idx] - delta).requires_grad_()
    ticks = [0, 3, 5]
    delay = torch.tensor(ticks)[:, None] / 5
    pred = Drive("timed").torques(q, qd, target, previous, delay, context)
    measured = torch.empty(3, 5, 12)
    for lane, wait in enumerate(ticks):
        # Install the actual sampled coefficients, including motor strength and bias.
        model.actuator_gainprm[:, 0] = dr.sim.model.actuator_gainprm[lane, :, 0].numpy()
        model.actuator_biasprm[:, :3] = dr.sim.model.actuator_biasprm[lane, :, :3].numpy()
        for tick in range(5):
            # Use matched states to isolate the PD equation. This does not
            # claim a constant-velocity proxy reproduces five integrated steps.
            data.qpos[:] = (q[lane] + .004 * tick * qd[lane]).numpy()
            data.qvel[:] = qd[lane].numpy()
            data.ctrl[:] = (previous if tick < wait else target)[lane].detach().numpy()
            mujoco.mj_forward(model, data)
            measured[lane, tick] = torch.from_numpy(data.qfrc_actuator[idx])
    torch.testing.assert_close(pred, measured, atol=4e-6, rtol=2e-6)
    # At interior torques the local derivative is Kp. A clipped actuator
    # transmits no increase in command, nor does a still-delayed target.
    active = ((measured > -6.) & (measured < 5.)).float()
    current = torch.arange(5)[None, :, None] >= torch.tensor(ticks)[:, None, None]
    now, old = torch.autograd.grad(pred.sum(), (target, previous))
    torch.testing.assert_close(now, context[:, :12] * (active * current).sum(1))
    torch.testing.assert_close(old, context[:, :12] * (active * ~current).sum(1))


def test_lab_context_uses_live_warp_views(monkeypatch):
    import pytest
    pytest.importorskip("isaaclab")
    from qyro_t1.lab_physics import context, SimulationContext
    from t1.dynamics import DEPLOY_FIELDS

    bodies, motors = _servos(_layout(monkeypatch))
    # A free base, fourteen hinge bodies and two fixed links reproduce the
    # tensor layout needed by DeployDynamics without robot meshes or weights.
    xml = f"""<mujoco><worldbody>
      <geom name="floor" type="plane" size="3 3 .1" priority="1" condim="6"/>
      <body name="BASELINK" pos="0 0 .36"><freejoint/><geom type="sphere" size=".1"/>
        {bodies}
        <body pos="-.2 0 0"><geom type="sphere" size=".04"/></body>
        <body pos="-.4 0 0"><geom type="sphere" size=".04"/></body>
      </body></worldbody><actuator>{motors}</actuator></mujoco>"""
    ctx = context(xml, 3, "cpu", .004, DEPLOY_FIELDS)
    try:
        ctx.reset()
        sim = ctx.backend_manager
        dr = DeployDynamics(sim, seed=5, paired=False, episode_ticks=4500)
        dr.reset(torch.arange(3))
        first = dr.physics_context()
        dr.reset(torch.tensor([2]))
        second = dr.physics_context()
        assert torch.equal(first[:2], second[:2]) and not torch.equal(first[2], second[2])
        torch.testing.assert_close(second[:, :12], sim.model.actuator_gainprm[..., 0])
        torch.testing.assert_close(second[:, 12:24], -sim.model.actuator_biasprm[..., 2])
        torch.testing.assert_close(second[:, -2] * 2 + 1, dr.wheel_params()[:, 2])
    finally:
        SimulationContext.clear_instance()
