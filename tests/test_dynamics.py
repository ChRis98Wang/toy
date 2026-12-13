"""Tests against real per-world MuJoCo Warp arrays, including contacts and servo effort."""

from contextlib import contextmanager
import math

import pytest
import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv

from qyro_t1.registry import env_cfg
from t1 import robot
from t1.course import layout
from t1.domain import check_checkpoint, manifest, pack_checkpoint
from t1.dynamics import MODEL_FIELDS, damping_ratio
from tools.probes import PlaySimulator, PlayTask


@contextmanager
def world(*, paired=False, steps=900):
    cfg = env_cfg(play=paired, limit_n=0.5, toys=16, seed=101, dr_profile="dynamics")
    cfg.scene.num_envs = 3
    cfg.episode_length_s = steps * 0.02
    cfg.actions["legs"].mixed_start = False
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        legs = env.action_manager.get_term("legs")
        yield env, legs, legs.dynamics
    finally:
        env.close()


def test_dynamics_per_link_servos_and_lane_resets():
    with world() as (env, legs, dr):
        sim, m = env.sim, env.sim.model
        default = sim.get_default_field
        assert legs.task.toys == layout(101, 16)
        assert env.sim.mj_model.nu == 12
        assert all(sim.mj_model.dof_damping[i + 6] == 0.5 for i in robot.WHEEL_INDICES)
        assert (m.body_mass[:, 0] == 0).all()
        assert (m.body_ipos[:, 0] == 0).all()
        assert torch.allclose(m.body_subtreemass[:, dr.base], m.body_mass.sum(1))
        mass = m.body_mass[:, 1:] / default("body_mass")[1:]
        inertia = m.body_inertia[:, 1:] / default("body_inertia")[1:]
        assert (0.9 <= mass).all() and (mass <= 1.1).all()
        assert (0.9 <= inertia).all() and (inertia <= 1.1).all()
        assert torch.allclose(inertia, inertia[..., :1].expand_as(inertia))
        assert not torch.allclose(inertia[..., 0], mass)
        offset = m.body_ipos[:, 1:] - default("body_ipos")[1:]
        assert offset.abs().max() <= 0.003 and offset.abs().min() > 0
        kp, kd = m.actuator_gainprm[..., 0], -m.actuator_biasprm[..., 2]
        assert torch.equal(kp, -m.actuator_biasprm[..., 1])
        assert (64 <= kp).all() and (kp <= 96).all()
        assert (3.2 <= kd).all() and (kd <= 4.8).all()
        assert not torch.allclose(kp / 80, kd / 4)

        # Read actual solver effort at nonzero position error AND velocity.
        q = legs.qpos[:, [7 + i for i in robot.ACTUATED_INDICES]]
        legs.qvel[:, [6 + i for i in robot.ACTUATED_INDICES]] = 0.1
        sim.data.ctrl[:] = q + 0.01
        sim.forward()
        torch.testing.assert_close(
            sim.data.actuator_force[:], kp * 0.01 - kd * 0.1, atol=3e-5, rtol=1e-5
        )
        assert dr.start.min() >= 0 and dr.start.max() <= 4500 - 13
        assert (dr.pulse.abs() <= torch.tensor([1, 1, 1, 12.5, 3, 3])).all()
        dr.tick[:] = 42
        dr.wrench.fill_(1.0)
        initial = {field: getattr(m, field).clone() for field in MODEL_FIELDS}
        state = (
            dr.pulse.clone(),
            dr.start.clone(),
            legs.qpos.clone(),
            legs.qvel.clone(),
        )
        env.reset(env_ids=torch.tensor([1]))
        for field, values in initial.items():
            current = getattr(m, field)
            assert not torch.equal(current[1], values[1]), field
            assert torch.equal(current[[0, 2]], values[[0, 2]]), field
        assert dr.tick.tolist() == [42, 0, 42]
        assert (dr.wrench[[0, 2]] == 1).all() and not dr.wrench[1].any()
        assert torch.allclose(m.body_subtreemass[:, dr.base], m.body_mass.sum(1))
        for new, old in zip((dr.pulse, dr.start, legs.qpos, legs.qvel), state):
            assert torch.equal(new[[0, 2]], old[[0, 2]])
        for _ in range(6):
            env.reset(env_ids=torch.tensor([1]))
            ratio = m.body_mass[1, 1:] / default("body_mass")[1:]
            assert (0.9 <= ratio).all() and (ratio <= 1.1).all()
    with world() as (env, legs, dr):
        for field, values in initial.items():
            assert torch.equal(getattr(env.sim.model, field), values)
        assert torch.equal(dr.pulse, state[0]) and torch.equal(dr.start, state[1])


def test_dynamics_effective_floor_contacts_and_toy_termination():
    with world() as (env, legs, dr):
        m = env.sim.model
        assert (dr.restitution >= 0).all() and (dr.restitution <= 0.5).all()
        assert torch.allclose(
            m.geom_solref[:, dr.floor, 1], damping_ratio(dr.restitution)
        )
        mu = m.geom_friction[:, dr.floor, 0]
        assert (0.5 <= mu).all() and (mu <= 4.5).all()
        unchanged = torch.arange(m.geom_friction.shape[1]) != dr.floor
        assert (
            m.geom_friction[:, unchanged]
            == env.sim.get_default_field("geom_friction")[unchanged]
        ).all()
        # Exercise low friction below the foot's nominal 0.8 and verify actual contact mixing.
        mu[:] = torch.tensor([0.55, 2.0, 4.25])
        legs.qpos[:, 2] -= legs.task.feet(legs.state())[..., 2].amin(1) + 0.006
        env.sim.forward()
        ct = env.sim.wp_data.contact
        n = int(legs.count[0])
        floor_hits = (legs.geom[:n] == dr.floor).any(1)
        lanes = legs.world[:n][floor_hits].long()
        assert set(lanes.tolist()) == {0, 1, 2}
        assert torch.allclose(wp.to_torch(ct.friction)[:n][floor_hits, 0], mu[lanes])
        assert torch.allclose(
            wp.to_torch(ct.solref)[:n][floor_hits], m.geom_solref[lanes, dr.floor]
        )

        toy = legs.task.toys[0]
        foot = legs.task.feet(legs.state())[0, 0]
        legs.qpos[0, :2] += torch.tensor([toy.x, toy.y]) - foot[:2]
        legs.qpos[0, 2] += toy.h - foot[2] - 0.008
        env.sim.forward()
        env.step(torch.zeros(3, 12))
        assert legs.info["toy_termination"].tolist() == [True, False, False]
        assert legs.info["first_toy_force_n"][0] > 0.5
        assert 1 <= legs.info["first_toy_substep"][0] <= 5


def test_dynamics_body_pulse_impulse_and_solver_response():
    with world(paired=True) as (env, legs, dr):
        dr.pulse[:] = torch.tensor([1.0, 0, 0, 0, 3.0, 0])
        dr.start[:] = 2
        quat = torch.tensor([[math.sqrt(0.5), 0, 0, math.sqrt(0.5)]]).expand(3, -1)
        forces = []
        for _ in range(16):
            dr.apply(quat)
            forces.append(env.sim.data.xfrc_applied[:, dr.base].clone())
        target = torch.tensor([0, 1.0, 0, -3.0, 0, 0]).expand(3, -1)
        assert not torch.stack(forces[:2]).any() and not forces[-1].any()
        torch.testing.assert_close(forces[14], target * 0.5)
        torch.testing.assert_close(
            torch.stack(forces).sum(0) * env.physics_dt, target * 0.050
        )
        env.reset()
        legs.phase[:] = 0
        dr.start[:] = 0
        dr.pulse.zero_()
        dr.pulse[0, 3] = 8.0
        env.step(torch.zeros(3, 12))
        assert dr.tick.tolist() == [5, 5, 5]
        assert abs(legs.qvel[0, 3] - legs.qvel[1, 3]) > 0.01
        torch.testing.assert_close(legs.qvel[1], legs.qvel[2])
        env.step(torch.zeros(3, 12))
        env.step(torch.zeros(3, 12))
        assert not dr.wrench.any()


def test_dynamics_paired_replay_manifest_and_checkpoint():
    with world(paired=True, steps=40) as (env, legs, dr):
        saved = manifest(env, "dynamics", 101, 16, evaluation=True)
        assert saved["seed"] == 101 and saved["version"] == 2
        replay = PlaySimulator(
            PlayTask(seed=101, toys=16), 0.5, limit_n=0.5, dynamics_seed=101, steps=40
        )
        for field, values in saved["readback_first_lanes"].items():
            assert values == replay.dynamics.report()["readback_first_lanes"][field] * 3
        env.reset(env_ids=torch.tensor([0]))
        assert manifest(env, "dynamics", 101, 16, evaluation=True) == saved
        ck = pack_checkpoint("dynamics")
        check_checkpoint(ck, "dynamics")
        for wrong in ("off", "pilot", "holdout"):
            with pytest.raises(ValueError):
                check_checkpoint(ck, wrong)
        with pytest.raises(ValueError):
            check_checkpoint({}, "dynamics")
