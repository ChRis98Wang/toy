"""Compare the two IK priors on the empty T1 course with native CPU MuJoCo.

This probe drives the servos without loading an actor, checkpoint, or ToF data.
The optional latent perturbations are synthetic, with shared draws per lane.
"""
import argparse
from functools import cache
import json
import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from forget_me_not.t1 import gait, mix_i_dr, nominal_gait, rl_clock, waypoint
from forget_me_not.t1.distill_navigation import NavigationPackets
from forget_me_not.t1.distill_policy import student_observation
from t1 import course, dynamics, leg_ik, robot, waypoints
from t1.eth.rotations import quat_to_mat
from t1.feedback import Feedback
from t1.gait import PrecisionTrot, Trot


@cache
def previous_geometry():
    settings = dict(frequency=1.65, duty=.60, speed=.20, lift=.079)
    curve, solver = Trot("cpu", **settings), PrecisionTrot("cpu", **settings)
    hips = torch.tensor(robot._HIP_OFFSETS)
    foot_x, foot_y = hips[:, 0] + solver.x, hips[:, 1] + solver.hip_y
    return curve, solver, foot_x, foot_y


def previous_action(obs, command, home, scale, lo, hi):
    """December 29 prior, retained here for paired measurement."""
    curve, solver, foot_x, foot_y = previous_geometry()
    phase = (torch.atan2(obs[..., -2], obs[..., -1]) / math.tau + gait.DT * curve.hz) % 1.
    _, wave, progress = curve.clock(phase)
    x, y, sin_heading, _, seconds = command.unbind(-1)
    distance = torch.hypot(x, y)
    bearing = y / distance.clamp_min(waypoint.RADIUS)
    activity = (distance / waypoint.RADIUS).clamp_max(1.)[..., None]
    turn = .20 * activity * (1.5 * bearing + .5 * sin_heading).clamp(-1., 1.)[..., None]
    drive = (x / waypoint.RADIUS).clamp(0., 1.)[..., None]
    dx = ((drive - 1.) * curve.stride - turn * foot_y) * (progress - .5) + (activity - 1.) * curve.center
    dy = turn * foot_x * (progress - .5)
    q = solver.joint_targets(phase, wave * activity, progress, torch.stack((dx, dy), -1))
    active = (seconds[..., None] > 0.) & (activity > 0.)
    return torch.where(active, (q.clamp(lo, hi) - home) / scale, 0.)


def make_models(lanes, seconds, seed, dr, delays, init, extended):
    """Run the exact deployed model and feedback randomizer against native arrays."""
    xml = course.scene_xml(robot.robot_xml(), [], dr_profile="deploy")
    native = [mujoco.MjModel.from_xml_string(xml) for _ in range(lanes)]
    for m in native:
        m.opt.timestep = .004
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        m.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
        m.opt.impratio, m.opt.tolerance, m.opt.ls_tolerance = 1., 1e-8, .01
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        m.opt.iterations, m.opt.ls_iterations, m.opt.ccd_iterations = 12, 8, 32
    data = [mujoco.MjData(m) for m in native]
    m = native[0]
    for model, datum in zip(native, data):
        mujoco.mj_resetDataKeyframe(model, datum, model.key("home").id)
        mujoco.mj_forward(model, datum)
    qpos = torch.as_tensor(np.stack([d.qpos for d in data]), dtype=torch.float32)
    qvel = torch.as_tensor(np.stack([d.qvel for d in data]), dtype=torch.float32)
    defaults = {k: torch.tensor(getattr(m, k), dtype=torch.float32) for k in dynamics.DEPLOY_FIELDS}
    fields = SimpleNamespace(**{k: v.expand(lanes, *v.shape).clone() for k, v in defaults.items()})
    sim = SimpleNamespace(num_envs=lanes, mj_model=m, mj_data=data[0], model=fields,
                          data=SimpleNamespace(qpos=qpos, qvel=qvel,
                                               xfrc_applied=qpos.new_zeros(lanes, m.nbody, 6)),
                          get_default_field=defaults.__getitem__)
    feedback = Feedback(qpos.new_tensor(robot.HOME), lanes, "cpu", seed, False)
    ids = torch.arange(lanes)
    randomizer = None
    offsets = .45 + .50 * (ids % 4 >= 2).float()
    qpos[:, 0] -= offsets
    if dr:
        randomizer = dynamics.DeployDynamics(sim, seed=seed, paired=False,
                                             episode_ticks=round(seconds / .004))
        if extended:
            randomizer.base_com_m = mix_i_dr.BASE_COM_M
            randomizer.payload_kg = mix_i_dr.PAYLOAD_KG
            randomizer.motor_scale = mix_i_dr.MOTOR_SCALE
        weak_share = dynamics.WEAK_SHARE
        try:
            dynamics.WEAK_SHARE = 0.
            randomizer.reset(ids)
        finally:
            dynamics.WEAK_SHARE = weak_share
        if init:
            randomizer.initialise(ids)
        else:
            randomizer.init_lift.zero_()
        feedback.reset(ids, randomizer.intensity)
    else:
        feedback.reset(ids, qpos.new_zeros(lanes))
    if delays != "sampled":
        feedback.cmd_ticks.fill_(int(delays) // 4)
        feedback.obs_ticks.fill_(int(delays) // 20)
    for i, (model, datum) in enumerate(zip(native, data)):
        if dr:
            for name in defaults:
                getattr(model, name)[:] = getattr(fields, name)[i]
            mujoco.mj_setConst(model, datum)
        datum.qpos[:] = qpos[i]
        datum.qvel[:] = qvel[i]
        datum.ctrl[:] = robot.HOME
        mujoco.mj_forward(model, datum)
    return native, data, sim, feedback, randomizer, offsets


def state(sim):
    p, v = sim.data.qpos, sim.data.qvel
    rotation = quat_to_mat(p[:, 3:7])
    return (p[:, :3], rotation, v[:, :3], (rotation @ v[:, 3:6, None]).squeeze(-1),
            p[:, 7:], v[:, 6:])


@torch.no_grad()
def trial(args, mode):
    lanes = args.lanes
    models, data, sim, feedback, dr, offsets = make_models(
        lanes, args.seconds, args.seed, not args.no_dr, args.delays, not args.no_init,
        args.mix_i_dr,
    )
    ids = torch.arange(lanes)
    start_phase = .50 * (ids % 2).float()
    start_x = sim.data.qpos[:, 0].clone()
    initial = state(sim)
    routes = waypoints.FanSampler(args.seed, False, "cpu").initial(initial)
    clear_waypoint = None
    if args.clear_fan:
        from forget_me_not.t1.distill_env import clear_waypoint
        routes = clear_waypoint(routes)
    if args.straight:
        routes[:, 0] = waypoints.GOAL_X + waypoints.FINISH_LEAD_M
        routes[:, 1:3] = 0.
    home = torch.tensor(gait.HOME, dtype=torch.float32)
    scale = torch.tensor(gait.SCALE, dtype=torch.float32)
    lo, hi = (bound.flatten() for bound in leg_ik.limits(home))
    lo = torch.maximum(lo, torch.tensor(gait.LIMITS[:, 0], dtype=home.dtype))
    hi = torch.minimum(hi, torch.tensor(gait.LIMITS[:, 1], dtype=home.dtype))
    limits = torch.stack((lo, hi)).numpy()
    actuated = torch.tensor(robot.ACTUATED_INDICES)
    history = None
    if args.mix_i_dr:
        sensors = SimpleNamespace(n=lanes, device="cpu", actuated=actuated, feedback=feedback,
                                  qpos=sim.data.qpos, qvel=sim.data.qvel)
        history = mix_i_dr.SensorHistory(sensors, args.seed)
        history.reset(ids, feedback)
    navigation = None
    if args.packet_dr:
        navigation = NavigationPackets(args.seed, feedback.intensity)
        navigation.reset(torch.ones(lanes, dtype=torch.bool), feedback.intensity)
    noise = torch.Generator().manual_seed(args.seed + 1)
    biases = args.bias * torch.randn((lanes, 12), generator=noise)
    previous = home.expand(lanes, -1).clone()
    done = np.zeros(lanes, dtype=bool)
    outcomes = [None] * lanes
    peaks = np.zeros(lanes)
    torque_peak = np.zeros(lanes)
    ticks_saturated = np.zeros(lanes, dtype=int)
    ticks_clipped = np.zeros(lanes, dtype=int)
    stance_loaded = np.zeros(lanes, dtype=int)
    stance_count = np.zeros(lanes, dtype=int)
    swing_unloaded = np.zeros(lanes, dtype=int)
    swing_count = np.zeros(lanes, dtype=int)
    minimum_up = np.ones(lanes)
    minimum_z = np.full(lanes, 1.)
    mean_roll = np.zeros(lanes)
    mean_pitch = np.zeros(lanes)
    clock = Trot("cpu", frequency=rl_clock.HZ, duty=rl_clock.SLOW["duty"])
    model = models[0]
    sole_indices = {model.geom(name).id: i for i, name in enumerate(robot.FOOT_GEOMS)}
    floor_id = model.geom("floor").id
    wrench = np.empty(6)
    total = round(args.seconds / gait.DT)
    prior = previous_action if mode == "previous" else nominal_gait.nominal_action
    residual_scale = 1. if mode == "previous" else rl_clock.RESIDUAL_SCALE
    if args.residual_scale is not None:
        residual_scale = args.residual_scale
    for tick in range(total):
        phase = (start_phase + tick * gait.DT * clock.hz) % 1.
        p, rotation, _, omega, q, qd = feedback.observe(state(sim))
        yaw = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
        command = torch.from_numpy(waypoint.encode(np, p[:, :2].numpy(), yaw.numpy(),
                                                   routes[:, :2].numpy(), routes[:, 2].numpy(),
                                                   np.full(lanes, args.seconds - tick * gait.DT)))
        if navigation is not None:
            command = navigation(command)
        local = (rotation.transpose(-1, -2) @ omega[..., None]).squeeze(-1)
        obs = student_observation(local, -rotation[:, 2], q[:, actuated], qd[:, actuated], previous, phase)
        if history is not None:
            history.apply(obs, sensors, preview=False)
        if mode != "direct":
            angles = prior(obs, command, home, scale, lo, hi)
        else:
            angles = torch.zeros_like(previous)
        latent = biases + args.noise * torch.randn((lanes, 12), generator=noise)
        displacement = latent if mode == "direct" else residual_scale * latent.tanh()
        target = home + scale * (angles + displacement)
        unclipped = target.numpy()
        clipped = np.clip(unclipped, *limits)
        ticks_clipped += (unclipped != clipped).sum(axis=-1) * ~done
        target = torch.from_numpy(clipped)
        previous = target
        seq = feedback.command_sequence(target)
        peaks = np.maximum(peaks, (target - home).abs().amax(-1).numpy() * ~done)
        foot_force = np.zeros((lanes, 4))
        for substep in range(5):
            if history is not None and substep in (3, 4):
                sensors.substep = substep
                history.record(sensors)
            if dr is not None:
                dr.apply(sim.data.qpos[:, 3:7])
            sent = feedback.command(target, substep, sequence=seq).numpy()
            for lane in np.flatnonzero(~done):
                m, d = models[lane], data[lane]
                d.ctrl[:] = sent[lane]
                if dr is not None:
                    d.xfrc_applied[:] = sim.data.xfrc_applied[lane]
                mujoco.mj_step(m, d)
                # Copy the actual solver state before the next body-frame pulse.
                sim.data.qpos[lane] = torch.from_numpy(d.qpos)
                sim.data.qvel[lane] = torch.from_numpy(d.qvel)
                max_effort = np.abs(d.actuator_force).max()
                torque_peak[lane] = max(torque_peak[lane], max_effort)
                ticks_saturated[lane] += np.count_nonzero(np.abs(d.actuator_force) >= 31.999)
                for index, contact in enumerate(d.contact):
                    a, b = contact.geom
                    peer = b if a == floor_id else a if b == floor_id else -1
                    if peer in sole_indices:
                        mujoco.mj_contactForce(m, d, index, wrench)
                        foot_force[lane, sole_indices[peer]] += wrench[0]
        next_phase = (phase + gait.DT * clock.hz) % 1.
        stance = clock.clock(next_phase)[0].numpy()
        loaded = foot_force > (5 * 2.)
        stance_count += stance.sum(-1) * ~done
        stance_loaded += (stance & loaded).sum(-1) * ~done
        swing_count += (~stance).sum(-1) * ~done
        swing_unloaded += (~stance & ~loaded).sum(-1) * ~done
        true_pose = state(sim)
        position, rotation = (a.numpy() for a in true_pose[:2])
        up = rotation[:, 2, 2]
        mean_roll += np.abs(rotation[:, 2, 1]) * ~done
        mean_pitch += np.abs(rotation[:, 2, 0]) * ~done
        minimum_up = np.minimum(minimum_up, np.where(done, 1., up))
        minimum_z = np.minimum(minimum_z, np.where(done, 1., position[:, 2]))
        for lane in np.flatnonzero(~done):
            x, y, z = position[lane]
            reason = None
            if not np.isfinite(position[lane]).all():
                reason = "numeric"
            elif z < .205 or up[lane] < .62:
                reason = "fall"
            elif abs(y) > course.FAN_HALF_WIDTH - .14 or x < -.30 - offsets[lane]:
                reason = "outside"
            elif x > waypoints.GOAL_X:
                reason = "goal"
            elif tick + 1 == total:
                reason = "timeout"
            if reason is None:
                continue
            done[lane] = True
            elapsed = (tick + 1) * gait.DT
            outcomes[lane] = dict(reason=reason, time_s=elapsed, phase=float(start_phase[lane]),
                                  x_m=float(x), y_m=float(y), speed_m_s=float(x - start_x[lane]) / elapsed,
                                  min_body_z_m=float(minimum_z[lane]), min_upright=float(minimum_up[lane]),
                                  mean_roll_sine=float(mean_roll[lane] / (tick + 1)),
                                  mean_pitch_sine=float(mean_pitch[lane] / (tick + 1)),
                                  peak_joint_offset_rad=float(peaks[lane]), peak_torque_nm=float(torque_peak[lane]),
                                  torque_saturated_fraction=float(ticks_saturated[lane] / ((tick + 1) * 60)),
                                  joint_clip_fraction=float(ticks_clipped[lane] / ((tick + 1) * 12)),
                                  stance_loaded=float(stance_loaded[lane] / max(1, stance_count[lane])),
                                  swing_unloaded=float(swing_unloaded[lane] / max(1, swing_count[lane])),
                                  command_delay_ms=int(feedback.cmd_ticks[lane] * 4),
                                  observation_delay_ms=int(feedback.obs_ticks[lane] * 20),
                                  imu_delay_ms=float(history.lags[lane, 0]) if history is not None else 0.,
                                  encoder_delay_ms=float(history.lags[lane, 1]) if history is not None else 0.,
                                  start_x_m=float(start_x[lane]),
                                  initial_lift_m=float(dr.init_lift[lane]) if dr is not None else 0.,
                                  floor_friction=float(models[lane].geom_friction[models[lane].geom("floor").id, 0]))
        if done.all():
            break
        if not args.straight:
            routes = waypoints.advance(routes, true_pose)
            if clear_waypoint is not None:
                routes = clear_waypoint(routes)
    return dict(mode=mode, result={k: sum(row["reason"] == k for row in outcomes)
                                   for k in ("goal", "fall", "outside", "timeout", "numeric")},
                mean_x_speed_m_s=float(np.mean([row["speed_m_s"] for row in outcomes])),
                median_x_speed_m_s=float(np.median([row["speed_m_s"] for row in outcomes])),
                mean_torque_saturated_fraction=float(np.mean([row["torque_saturated_fraction"] for row in outcomes])),
                mean_stance_loaded=float(np.mean([row["stance_loaded"] for row in outcomes])),
                mean_swing_unloaded=float(np.mean([row["swing_unloaded"] for row in outcomes])),
                lanes=outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lanes", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=18.)
    parser.add_argument("--seed", type=int, default=31517)
    parser.add_argument("--modes", nargs="+", choices=("previous", "current", "direct"), default=("previous", "current"))
    parser.add_argument("--noise", type=float, default=0., help="Independent latent standard deviation per 50 Hz tick")
    parser.add_argument("--bias", type=float, default=0., help="Persistent latent standard deviation per lane and joint")
    parser.add_argument("--residual-scale", type=float)
    parser.add_argument("--no-dr", action="store_true")
    parser.add_argument("--no-init", action="store_true")
    parser.add_argument("--mix-i-dr", action="store_true",
                        help="Apply the extended V5 physical and proprioception DR on top of deploy DR")
    parser.add_argument("--packet-dr", action="store_true", help="Apply the V5 navigation packet model")
    parser.add_argument("--clear-fan", action="store_true", help="Use V5 front-square clear fan waypoints")
    parser.add_argument("--imu-gain", choices=("gated", "fixed", "reduced"), default="gated",
                        help="Run the candidate or hold the feedback at either end of its gain range")
    parser.add_argument("--straight", action="store_true")
    parser.add_argument("--delays", choices=("sampled", "0", "20"), default="sampled")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if torch.cuda.is_available():
        parser.error("This probe requires CUDA to be hidden")
    if args.mix_i_dr and args.no_dr:
        parser.error("--mix-i-dr requires deploy DR")
    if args.imu_gain == "fixed":
        nominal_gait._recovery_weight = lambda lean: torch.ones_like(lean[..., 0])
    elif args.imu_gain == "reduced":
        nominal_gait._recovery_weight = lambda lean: torch.zeros_like(lean[..., 0])
    options = vars(args).copy()
    options.pop("output")
    report = dict(settings=options, mujoco=mujoco.__version__, control_hz=50, physics_hz=250,
                  contact_measurement="sole/hub-floor normal force above 2 N over five substeps, binary phase",
                  terrain="empty", actor="analytic prior plus optional synthetic latent perturbations", tests=[])
    for mode in args.modes:
        result = trial(args, mode)
        report["tests"].append(result)
        print(json.dumps({k: v for k, v in result.items() if k != "lanes"}), flush=True)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
