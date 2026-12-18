"""Check deploy against solver data, including single-world replay."""

from contextlib import contextmanager
import json

import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv

from qyro_t1.registry import env_cfg
from t1 import robot
from t1.domain import DEPLOY_VERSION, manifest
from t1.dynamics import DEPLOY_FIELDS, DeployDynamics, LEG_ADDITIONS
from tools.probes import PlaySimulator, PlayTask


@contextmanager
def world(*, paired=False):
    cfg = env_cfg(play=paired, limit_n=0.5, toys=16, seed=101, dr_profile="deploy")
    cfg.scene.num_envs = 3 if paired else 32
    cfg.actions["legs"].mixed_start = False
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        legs = env.action_manager.get_term("legs")
        assert isinstance(legs.dynamics, DeployDynamics)
        yield env, legs, legs.dynamics
    finally:
        env.close()


def test_deploy_solver_parameters_and_lane_reset():
    with world() as (env, legs, dr):
        sim, m = env.sim, env.sim.model
        default = sim.get_default_field
        assert (dr.intensity == 1).any() and (dr.intensity == 0.2).any()
        mass = m.body_mass[:, 1:].clone()
        mass[:, dr.base - 1] -= dr.payload
        mass /= default("body_mass")[1:]
        assert (mass >= 0.8).all() and (mass <= 1.2).all()
        assert (dr.payload >= -0.5).all() and (dr.payload <= 1).all()
        torch.testing.assert_close(m.body_subtreemass[:, dr.base], m.body_mass.sum(-1))
        inertia = m.body_inertia[:, 1:] / default("body_inertia")[1:]
        assert (inertia >= 0.8).all() and (inertia <= 1.2).all()
        torch.testing.assert_close(inertia, inertia[..., :1].expand_as(inertia))
        com = m.body_ipos[:] - default("body_ipos")
        assert 0.003 < com.abs().max() <= 0.010
        assert not com[:, [0, *dr.wheel_links]].any()

        # Compare WM conditioning to the actual diagonal, not just link inertia.
        wheel = dr.wheel_dofs
        assert (m.dof_damping[:, wheel] == 0.5).all()
        nominal = sim.mj_data.qM[sim.mj_model.dof_Madr[wheel]]
        sim.forward()
        observed = sim.data.qM[:, wheel, wheel] / torch.tensor(nominal, dtype=torch.float32)
        torch.testing.assert_close(observed, dr.wheel_params()[:, :2], atol=2e-4, rtol=2e-4)
        for field, upper in LEG_ADDITIONS.items():
            baseline = default(field)
            actual = getattr(m, field)
            assert (actual[:, wheel] == baseline[wheel]).all()
            assert (actual[:, dr.leg_dofs] >= 0.8 * baseline[dr.leg_dofs]).all()
            assert (actual[:, dr.leg_dofs] <= 1.2 * baseline[dr.leg_dofs] + upper).all()
        assert (sim.data.nf[:] >= 12).all()  # Real friction-loss constraints.
        kp, kd = m.actuator_gainprm[..., 0], -m.actuator_biasprm[..., 2]
        assert (dr.motor >= 0.9).all() and (dr.motor <= 1.2).all()
        assert (kp / dr.motor - 80).abs().max() <= 16
        assert (kd / dr.motor - 4).abs().max() <= 0.8
        assert 0 < dr.offset.abs().max() <= 0.01
        legs.qvel[:, dr.leg_dofs] = 0.1
        sim.data.ctrl[:] = legs.qpos[:, [i + 1 for i in dr.leg_dofs]] + 0.01
        sim.forward()
        torch.testing.assert_close(
            sim.data.actuator_force[:], kp * (0.01 + dr.offset) - kd * 0.1,
            atol=4e-5, rtol=1e-5,
        )

        initial = {field: getattr(m, field).clone() for field in DEPLOY_FIELDS}
        old = (legs.qpos.clone(), legs.qvel.clone())
        env.reset(env_ids=torch.tensor([1]))
        for name, values in initial.items():
            current = getattr(m, name)
            assert not torch.equal(current[1], values[1]), name
            assert torch.equal(current[[0, 2]], values[[0, 2]]), name
        for current, values in zip((legs.qpos, legs.qvel), old):
            assert torch.equal(current[[0, 2]], values[[0, 2]])


def test_deploy_spawn_and_actual_floor_contacts():
    with world() as (env, legs, dr):
        from t1.leg_ik import limits
        lo, hi = limits(legs.qpos)
        leg = legs.qpos[:, [d + 1 for d in dr.leg_dofs]]
        assert (leg >= lo.flatten()).all() and (leg <= hi.flatten()).all()
        assert 0.1 < dr.init_leg.abs().max() <= 0.200001
        torch.testing.assert_close(leg - torch.tensor(robot.HOME), dr.init_leg)
        assert 1 < dr.init_wheel.abs().max() <= 2
        torch.testing.assert_close(legs.qvel[:, dr.wheel_dofs], dr.init_wheel)
        sim = env.sim
        sim.forward()
        contact = sim.wp_data.contact
        n = int(legs.count[0])
        assert (wp.to_torch(contact.dist)[:n] >= -0.001).all()

        # Push the feet into the floor and check priority, sliding AND rolling.
        legs.qpos[:, 2] -= legs.task.feet(legs.state())[..., 2].amin(1) + 0.006
        sim.forward()
        n = int(legs.count[0])
        hit = (legs.geom[:n] == dr.floor).any(1)
        lanes = legs.world[:n][hit].long()
        assert len(lanes.unique()) == env.num_envs
        assert (wp.to_torch(contact.dim)[:n][hit] == 6).all()
        friction = wp.to_torch(contact.friction)[:n][hit]
        mu, rolling = dr.wheel_params()[:, 2:].unbind(-1)
        assert 0.1 <= mu.min() < 0.5 and 1.5 < mu.max() <= 4.5
        assert (0.00035 <= rolling).all() and (rolling <= 0.0021).all()
        torch.testing.assert_close(friction[:, 0], mu[lanes])
        torch.testing.assert_close(friction[:, 3], rolling[lanes])
        torch.testing.assert_close(friction[:, 4], rolling[lanes])


def test_deploy_paired_replay_and_periodic_impulse():
    with world(paired=True) as (env, legs, dr):
        saved = manifest(env, "deploy", 101, 16, evaluation=True)
        assert saved["version"] == DEPLOY_VERSION
        json.dumps(saved, allow_nan=False)
        replay = PlaySimulator(
            PlayTask(seed=101, toys=16), 0.5, limit_n=0.5, dynamics_seed=101, dr_profile="deploy"
        )
        for field, values in replay.dynamics.report()["readback_first_lanes"].items():
            assert saved["readback_first_lanes"][field] == values * 3, field
        torch.testing.assert_close(legs.qpos, replay.qpos.expand_as(legs.qpos))
        torch.testing.assert_close(legs.qvel, replay.qvel.expand_as(legs.qvel))
        assert (dr.period >= 750).all() and (dr.period <= 1500).all()
        start = dr.start.clone()
        for i in range(2):
            torch.testing.assert_close(dr.start, start + i * dr.period)
            dr.tick.copy_(dr.start)
            total = torch.zeros_like(dr.wrench)
            for _ in range(13):
                dr.apply(legs.qpos[:, 3:7])
                total += dr.wrench
            torch.testing.assert_close(total * env.physics_dt, dr.pulse * 0.050)
            dr.apply(legs.qpos[:, 3:7])
            assert not dr.wrench.any()
        env.reset()
        assert manifest(env, "deploy", 101, 16, evaluation=True) == saved


def test_partial_reset_preserves_other_sensor_frames_and_transition():
    with world(paired=True) as (env, legs, dr):
        env.step(torch.zeros_like(legs.prev))
        original = tuple(x.clone() for x in legs.policy_state())
        age = legs.feedback.age.clone()
        frame = legs.transition["dr_previous"].clone()
        env.reset(env_ids=torch.tensor([0]))
        assert legs.feedback.age.tolist() == [1, *age[1:].tolist()]
        for after, before in zip(legs.policy_state(), original):
            torch.testing.assert_close(after[1:], before[1:])
        for sensed, now in zip(legs.feedback.sensed, legs.state()):
            torch.testing.assert_close(sensed[0], now[0])
        torch.testing.assert_close(legs.transition["dr_previous"], frame)
