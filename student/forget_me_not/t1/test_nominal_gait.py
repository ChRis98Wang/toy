"""Check the assisted T1 geometry, controller boundary and physical direction."""
import math

import mujoco
import numpy as np
import pytest
import torch

from t1 import course, leg_ik, robot

from . import gait, nominal_gait, rl_clock
from .distill_policy import JointStudent, student_observation

_HOME = torch.tensor(gait.HOME, dtype=torch.float32)
_SCALE = torch.tensor(gait.SCALE, dtype=torch.float32)
_LO, _HI = (bound.flatten() for bound in leg_ik.limits(_HOME))
_FORWARD = torch.tensor([.60, 0., 0., 1., 18.])


def _obs(phase, gyro=None, gravity=None, q=None, qd=None, previous=None):
    home = _HOME.expand(*phase.shape, 12)
    zero = torch.zeros_like(home)
    return student_observation(
        zero[..., :3] if gyro is None else gyro,
        home.new_tensor([0., 0., -1.]).expand_as(zero[..., :3]) if gravity is None else gravity,
        home if q is None else q, zero if qd is None else qd,
        home if previous is None else previous, phase,
    )


def _actions(obs, cmd):
    return nominal_gait.nominal_action(obs, cmd, _HOME, _SCALE, _LO, _HI)


def test_batched_replay_matches_individual_ticks_across_clock_wrap():
    phase = (torch.arange(1000)[:, None] * gait.DT * rl_clock.HZ + torch.tensor([0., .5])) % 1.
    obs = _obs(phase)
    cmd = _FORWARD.expand(*phase.shape, 5)
    packed = _actions(obs, cmd)
    assert packed.shape == (1000, 2, 12)
    for i in (0, 1, 15, 29, 30, 999):
        torch.testing.assert_close(packed[i], _actions(obs[i], cmd[i]))
    with pytest.raises(ValueError, match="waypoint"):
        _actions(obs, cmd[0])


def test_stance_retracts_along_positive_x_with_calibrated_duty_and_stride():
    curve, *_ = nominal_gait._geometry(_HOME.device)
    phases = torch.arange(1000) / 1000.
    stance, _, _ = curve.clock(phases)
    torch.testing.assert_close(stance.float().mean(0), torch.full((4,), rl_clock.SLOW["duty"]),
                               atol=.0011, rtol=0.)
    assert curve.stride == pytest.approx(rl_clock.STRIDE)
    # The FL support starts at phase .45 and ends near .05 after the wrap.
    phase = torch.tensor([.451, .049])
    xyz, _ = nominal_gait._feet(_obs(phase), _FORWARD.expand(2, 5), phase)
    assert xyz[0, 0, 0] - xyz[1, 0, 0] == pytest.approx(rl_clock.STRIDE, abs=.001)
    assert xyz[0, 0, 2] == pytest.approx(-.378, abs=1.e-6)


def test_full_cycle_geometry_keeps_turns_and_bounded_imu_offsets_reachable():
    angle = torch.linspace(-math.pi, math.pi, 25)
    cmds = torch.stack((.60 * angle.cos(), .60 * angle.sin(), angle.sin(), angle.cos(),
                        torch.full_like(angle, 18.)), -1)
    phases = torch.arange(200)[:, None, None].expand(-1, len(cmds), 9) / 200
    lean_x, lean_y = map(torch.flatten, torch.meshgrid(
        torch.tensor([-.35, 0., .35]), torch.tensor([-.35, 0., .35]), indexing="ij"
    ))
    gravity = torch.stack((lean_x, lean_y, -(1. - lean_x.square() - lean_y.square()).sqrt()), -1)
    gyro = torch.stack((-6. * lean_y, 6. * lean_x, torch.zeros_like(lean_x)), -1)
    obs = _obs(phases, gyro=gyro.expand(*phases.shape, 3), gravity=gravity.expand(*phases.shape, 3))
    xyz, _ = nominal_gait._feet(obs, cmds[None, :, None].expand(*phases.shape, 5), phases)
    curve, model, *_ = nominal_gait._geometry(_HOME.device)
    angles, valid, error = leg_ik._solve_local(xyz, xyz.isfinite().all(-1), model, leg_ik.limits(_HOME))
    assert valid.all(), (~valid).sum().item()
    assert float(error.max()) < 1.e-5
    residual = _SCALE.reshape(4, 3) * rl_clock.RESIDUAL_SCALE
    assert ((angles - residual > _LO.reshape(4, 3)) & (angles + residual < _HI.reshape(4, 3))).all()
    upright, _ = nominal_gait._feet(_obs(phases), _FORWARD.expand(*phases.shape, 5), phases)
    _, wave, _ = curve.clock(phases)
    torch.testing.assert_close(upright[..., 2], -curve.z + rl_clock.SLOW["lift"] * wave,
                               atol=1e-6, rtol=0.)


def test_imu_lean_requests_larger_extension_on_the_leaning_side():
    phase = torch.zeros(2)
    gyro = torch.tensor([[-.5, 0., 0.], [.5, 0., 0.]])
    gravity = torch.tensor([[0., .10, -.995], [0., -.10, -.995]])
    obs = _obs(phase, gyro=gyro, gravity=gravity)
    cmd = _FORWARD.expand(2, 5)
    xyz, _ = nominal_gait._feet(obs, cmd, phase)
    assert (xyz[0, [0, 2], 2] < xyz[1, [0, 2], 2]).all()
    assert (xyz[0, [1, 3], 2] > xyz[1, [1, 3], 2]).all()


def test_imu_feedback_restores_recovery_gains_smoothly():
    lean = torch.tensor([[.02, 0.], [.085, 0.], [0., .145], [.205, 0.], [0., -.27]])
    weight = nominal_gait._recovery_weight(lean)
    torch.testing.assert_close(weight, torch.tensor([0., 0., .5, 1., 1.]), atol=1.e-6, rtol=0.)


def test_stand_at_expired_waypoint_and_limit_nominal_pd_under_measured_motion():
    phases = torch.tensor([.21, .21, .21])
    command = _FORWARD.repeat(3, 1)
    command[1, :2] = 0.
    command[2, 4] = 0.
    obs = _obs(phases).requires_grad_()
    action = _actions(obs, command.requires_grad_())
    assert not action.requires_grad
    assert action[0].abs().max() > .5 and not action[1:].any()
    qd = torch.full_like(_HOME, -6.)[None, :]
    obs = _obs(phases[:1], qd=qd)
    target = _HOME + _SCALE * _actions(obs, _FORWARD[None])
    effort = 80. * (target - _HOME) - 4. * qd
    assert effort.abs().max() <= 30. + 1.e-5
    assert effort.abs().max() == pytest.approx(30., abs=1.e-5)


def test_unreachable_leg_uses_home_without_replacing_other_legs():
    phases = torch.tensor([.21])
    obs = _obs(phases)
    cmd = _FORWARD[None]
    nominal = _actions(obs, cmd)
    assert nominal[..., :3].abs().max() > .5
    lower, upper = _LO.clone(), _HI.clone()
    lower[:3] = _HOME[:3] - .001
    upper[:3] = _HOME[:3] + .001
    restricted = nominal_gait.nominal_action(obs, cmd, _HOME, _SCALE, lower, upper)
    assert not restricted[..., :3].any()
    torch.testing.assert_close(restricted[..., 3:], nominal[..., 3:])


def test_zero_alpha_can_run_without_the_assisted_decoder(monkeypatch):
    model = JointStudent()
    latent = torch.linspace(-2., 2., 12)[None]
    expected = (model.home + model.joint_scale * latent).clamp(model.lo, model.hi)

    def forbid(*args, **kwargs):
        raise AssertionError("zero alpha must not evaluate IK")

    monkeypatch.setattr(nominal_gait, "nominal_action", forbid)
    torch.testing.assert_close(model.decode(latent), expected, rtol=0., atol=0.)


@pytest.mark.parametrize("start", [0., .5])
@pytest.mark.parametrize("delay", [0, 5])
def test_flat_cpu_mujoco_real_pd_passive_wheels_and_forward_progress(start, delay):
    model = mujoco.MjModel.from_xml_string(course.scene_xml(robot.robot_xml(), [], dr_profile="deploy"))
    model.opt.timestep = .004
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    model.opt.iterations, model.opt.ls_iterations, model.opt.ccd_iterations = 12, 8, 32
    assert model.nu == 12 and tuple(model.actuator(i).name for i in range(12)) == gait.MOTORS
    assert (model.actuator_gainprm[:, 0] == 80.).all() and (model.actuator_biasprm[:, 2] == -4.).all()
    assert (model.actuator_forcerange == [-32., 32.]).all()
    for wheel in ("RL_FOOT_Joint", "RR_FOOT_Joint"):
        assert model.dof_damping[model.joint(wheel).dofadr[0]] == .5
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    previous = _HOME[None]
    actuated = list(robot.ACTUATED_INDICES)
    for tick in range(150):
        phase = torch.tensor([(tick * gait.DT * rl_clock.HZ + start) % 1.])
        rotation = data.xmat[1].reshape(3, 3)
        gyro, gravity, q, qd = (
            torch.from_numpy(np.asarray(value, dtype=np.float32))[None] for value in
            (data.qvel[3:6], -rotation[2], data.qpos[7:][actuated], data.qvel[6:][actuated])
        )
        obs = _obs(phase, gyro=gyro, gravity=gravity, q=q, qd=qd, previous=previous)
        target = _HOME + _SCALE * _actions(obs, _FORWARD[None])
        if delay:
            data.ctrl[:] = previous[0].numpy()
            mujoco.mj_step(model, data, nstep=delay)
        if delay < 5:
            data.ctrl[:] = target[0].numpy()
            mujoco.mj_step(model, data, nstep=5 - delay)
        previous = target
        assert data.qpos[2] > .32 and data.xmat[1, 8] > .90
    assert math.isclose(data.time, 3.) and .15 < data.qpos[0] / data.time < .45
