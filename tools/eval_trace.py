"""Read-only instrumentation of Toy strict evaluation's solver steps and controller inputs."""

from math import isqrt

import numpy as np
import torch
import warp as wp

from t1 import robot
from t1.eth.rotations import quat_to_mat, yaw_mat
from t1.task import ACTION_CONTRACT
from tools.probes import BODIES


JOINT_LIMIT_TOL_RAD = 1e-4
FORCE_LIMIT_TOL = 1e-3


def at_limit(values, bounds, enabled, tolerance):
    lo, hi = bounds.T
    return np.asarray(enabled, dtype=bool) & ((values <= lo + tolerance) | (values >= hi - tolerance))


class EvalPhysics:
    """Read the real simulation around step, before mjlab can reset a lane.

    MuJoCo solves actuation, acceleration and contact at the start of each tick,
    then integrates. The recorder reads ctrl, qpos and qvel before that step and
    reads its solved outputs immediately afterward, on the same time axis.
    """

    def __init__(self, env, legs, max_steps, record):
        self.env, self.legs = env, legs
        self.model = env.sim.mj_model
        self.start_x = legs.qpos[:, 0].clone()
        self.events = {}
        self.seen_contact = torch.zeros_like(self.start_x, dtype=torch.bool)
        self.tick = -1
        self.frames = None
        self.max_steps = max_steps
        self.control_index = 0
        self.controls = {}
        self.by_pair = {}
        self.hooks = []
        if record:
            data = env.sim.wp_data
            self.ctrl = wp.to_torch(data.ctrl)
            self.qacc = wp.to_torch(data.qacc)
            self.torque = wp.to_torch(data.qfrc_actuator)
            self.actuator_force = wp.to_torch(data.actuator_force)
            self.joints = self.model.actuator_trnid[:, 0]
            self.qpos_ids = self.model.jnt_qposadr[self.joints].tolist()
            self.dof_ids = self.model.jnt_dofadr[self.joints].tolist()
            self.frames = {
                key: legs.qpos.new_empty(
                    max_steps * env.cfg.decimation, env.num_envs, width
                )
                for key, width in (
                    ("q_cmd", 12),
                    ("q", 12),
                    ("qd", 12),
                    ("torque", 12),
                    ("actuator_force", 12),
                    ("base_quat_wxyz", 4),
                    ("gyro", 3),
                    ("base_qacc_world", 3),
                    ("root_x_m", 1),
                    ("root_pos_world_m", 3),
                    ("root_vel_world_m_s", 3),
                    ("wheel_q_rad", 2),
                    ("wheel_qd_rad_s", 2),
                )
            }
            self.frames["contact_force_world_n"] = legs.qpos.new_empty(
                max_steps * env.cfg.decimation, env.num_envs, len(BODIES), 3
            )
        self._step = env.sim.step
        self._sample_forces = legs.sample_forces
        env.sim.step = self.step
        legs.sample_forces = self.sample_forces

    def close(self):
        self.env.sim.step = self._step
        self.legs.sample_forces = self._sample_forces
        for hook in self.hooks:
            hook.remove()

    def _record(self, buffer, **values):
        # Stay on the simulation device until a lane terminates. Copy now as
        # actions, phases and the simulator's state can be overwritten on reset.
        for key, value in values.items():
            if key not in buffer:
                buffer[key] = value.new_empty((self.max_steps, *value.shape))
            buffer[key][self.control_index].copy_(value)

    def capture_policy(self, agent, first_lane):
        """Observe the evaluated checkpoint, never the environment's own agent."""
        if self.frames is None:
            return
        pair = self.by_pair[first_lane] = {}
        heights = len(robot.LEGS) * len(agent.task.patch)

        def actor(_module, inputs, output):
            extra = inputs[1]
            self._record(
                pair, actor_proprio=inputs[0], actor_command=inputs[0][..., 51:],
                actor_terrain=extra[..., :heights], actor_foothold_xy_m=extra[..., heights:],
                actor_action=output,
            )

        def mlp(_module, inputs):
            self._record(pair, actor_input_normalized=inputs[0])

        def fpm(_module, _inputs, output):
            self._record(pair, fpm_offset_local_m=output)

        self.hooks.extend((
            agent.policy.register_forward_hook(actor),
            agent.policy.net.register_forward_pre_hook(mlp),
            agent.fpm.register_forward_hook(fpm),
        ))

    def capture_placement(self, first_lane, controller):
        self._record(
            self.by_pair.setdefault(first_lane, {}),
            placement_xy_m=controller.target_xy,
            placement_blocked=controller.blocked,
        )

    def begin_step(self, live, action):
        self.live = live
        if self.frames is not None:
            self._record(self.controls, action_requested=action)

    def finish_step(self, transition, info):
        if self.frames is None:
            return
        # transition retains both sides of the step, even after auto-reset.
        task = self.legs.task
        phase = transition["phase"]
        command_phase = task.advance(phase)
        stance, wave, progress = task.gait.clock(command_phase)
        expected, landing = task.gait.contact_clock(command_phase)
        state = transition["s"]
        if "route" in transition:
            self._record(self.controls, waypoint_world_xy_yaw=transition["route"][..., :3])
        if "dr_delay" in transition:
            self._record(self.controls, command_delay_ms=20 * transition["dr_delay"],
                         observation_delay_ms=20 * transition["dr_obs_delay"].long())
        self._record(
            self.controls,
            control_phase=phase,
            command_phase=command_phase,
            remaining_s=transition["remaining"],
            waypoint_command=task.waypoint(state, transition["remaining"], route=transition.get("route")),
            clock_stance=stance,
            clock_soft_stance=expected,
            clock_landing=landing,
            clock_wave=wave,
            clock_progress=progress,
            control_state_q_rad=state[4],
            control_state_qd_rad_s=state[5],
            foot_pos_world_m=task.feet(state),
            next_root_pos_world_m=transition["next_s"][0],
            action_previous=transition["prev_action"],
            action_applied=transition["action"],
            contact_before=transition["contact"],
            contact_after=transition["next_contact"],
            touchdown=info["touchdown"],
            fall=info["fall"],
            toy_termination=info["toy_termination"],
            peak_toy_force_n=info["peak_toy_force_n"],
            reward=transition["reward"],
            sync=info["sync"],
            proximity_cost=info["proximity_cost"],
            clock_reward=info["clock_reward"],
            touchdown_reward=info["touchdown_reward"],
            survival_reward=info["survival_reward"],
            progress_reward=info["progress_reward"],
        )
        if "toy_events" in info:
            self._record(
                self.controls,
                toy_events=info["toy_events"],
                toy_collision_cost=info["toy_collision_cost"],
                toy_contact_s=info["toy_contact_s"],
                toy_impulse_ns=info["toy_impulse_ns"],
                toy_event_peak_delta_n=info["toy_event_peak_delta_n"],
            )
        self.control_index += 1

    def step(self):
        self.tick += 1
        self.x = self.legs.qpos[:, 0].clone()
        frames = self.frames
        if frames is not None:
            qpos, qvel = self.legs.qpos, self.legs.qvel
            frames["q_cmd"][self.tick] = self.ctrl
            frames["q"][self.tick] = qpos[:, self.qpos_ids]
            frames["qd"][self.tick] = qvel[:, self.dof_ids]
            frames["base_quat_wxyz"][self.tick] = qpos[:, 3:7]
            frames["gyro"][self.tick] = qvel[:, 3:6]
            frames["root_x_m"][self.tick, :, 0] = self.x
            frames["root_pos_world_m"][self.tick] = qpos[:, :3]
            frames["root_vel_world_m_s"][self.tick] = qvel[:, :3]
            frames["wheel_q_rad"][self.tick] = qpos[:, 7:][:, robot.WHEEL_INDICES]
            frames["wheel_qd_rad_s"][self.tick] = qvel[:, 6:][:, robot.WHEEL_INDICES]
        self._step()
        if frames is not None:
            frames["torque"][self.tick] = self.torque[:, self.dof_ids]
            frames["actuator_force"][self.tick] = self.actuator_force
            frames["base_qacc_world"][self.tick] = self.qacc[:, :3]

    def sample_forces(self):
        result = self._sample_forces()
        if self.frames is not None:
            self.frames["contact_force_world_n"][self.tick] = result[..., :3]
        legs = self.legs
        guard = legs.toy_contacts
        if guard is None:
            return result
        # The guard is re-created every control step. Preserve the first hit
        # across the full episode even if a lane keeps walking or auto-resets.
        first = self.live & ~self.seen_contact & (guard.first == legs.substep)
        self.seen_contact |= first
        lanes = first.nonzero(as_tuple=True)[0].tolist()
        if not lanes:
            return result

        # Match the native guard's winning robot body against that tick's same
        # contact buffer. Its raw wrench was populated by the original sampler.
        geom = legs.geom.long().clamp(0, len(legs.groups) - 1)
        a, b = legs.groups[geom].unbind(-1)
        toy_geom = torch.where(a == -2, geom[:, 0], geom[:, 1])
        valid = (legs.ids < legs.count[0]) & (torch.minimum(a, b) == -2)
        norm = legs.wrench[:, :3].norm(dim=-1)
        stance = legs.task.gait.clock(legs.next_phase)[0]
        for i in lanes:
            match = valid & (legs.world == i) & (torch.maximum(a, b) == guard.body[i])
            strongest = toy_geom[match & (norm == guard.first_force[i])]
            toy = self.model.geom(int(strongest.min())).name.rsplit("/", 1)[-1]
            body = int(guard.body[i])
            self.events[i] = dict(
                body=body,
                clock_stance=bool(stance[i, body % 4]) if 0 <= body < 12 else None,
                first_substep=int(guard.first[i]),
                first_force_n=float(guard.first_force[i]),
                first_distance_m=float(self.x[i] - self.start_x[i]),
                first_time_s=self.tick * self.env.physics_dt,
                first_toy=toy,
            )
        return result

    def write(self, path, lane, steps, event_t, contact_leg):
        frames = self.frames
        end = steps * self.env.cfg.decimation
        data = {key: value[:end, lane].cpu().numpy() for key, value in frames.items()}
        times = np.arange(end, dtype=np.float64) * self.env.physics_dt
        pair = self.by_pair.get(lane - lane % 2, {})
        for buffer, i in ((self.controls, lane), (pair, lane % 2)):
            data.update({k: v[:steps, i].cpu().numpy() for k, v in buffer.items()})
        rotation = quat_to_mat(frames["base_quat_wxyz"][:end, lane]).cpu().numpy()
        fpm_active = "fpm_offset_local_m" in pair
        if "actor_foothold_xy_m" in pair and not fpm_active:
            # Fixed-centre scans skip the FPM hook. Preserve the per-foot
            # offset stream using the effective centres at observation time.
            d = self.env.cfg.decimation
            heading = yaw_mat(torch.from_numpy(rotation[::d]))[:, :2, :2].numpy()
            rel = data["foot_pos_world_m"][..., :2] - data["root_pos_world_m"][::d, None, :2]
            data["fpm_offset_local_m"] = data["actor_foothold_xy_m"].reshape(steps, 4, 2) - rel @ heading
        rpy = np.stack(
            (
                np.arctan2(rotation[:, 2, 1], rotation[:, 2, 2]),
                np.arctan2(
                    -rotation[:, 2, 0], np.hypot(rotation[:, 2, 1], rotation[:, 2, 2])
                ),
                np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0]),
            ),
            axis=-1,
        )
        accel = np.einsum("nij,ni->nj", rotation, data["base_qacc_world"])

        model = self.model
        joints = self.joints
        joint_range = model.jnt_range[joints]
        joint_force_range = model.jnt_actfrcrange[joints]
        limited = at_limit(
            data["q"], joint_range, model.jnt_limited[joints], JOINT_LIMIT_TOL_RAD
        )
        command_limited = at_limit(
            data["q_cmd"],
            model.actuator_ctrlrange,
            model.actuator_ctrllimited,
            JOINT_LIMIT_TOL_RAD,
        )
        saturated = at_limit(
            data["actuator_force"],
            model.actuator_forcerange,
            model.actuator_forcelimited,
            FORCE_LIMIT_TOL,
        ) | at_limit(
            data["torque"],
            joint_force_range,
            model.jnt_actfrclimited[joints],
            FORCE_LIMIT_TOL,
        )

        patch = self.legs.task.patch
        side = isqrt(len(patch))
        with path.open("xb") as file:
            np.savez_compressed(
                file,
                **data,
                schema_version=5,
                waypoint_command_fields=("x_heading_m", "y_heading_m", "sin_yaw_error", "cos_yaw_error", "remaining_s"),
                policy_obs_present="actor_proprio" in pair,
                fpm_active=fpm_active,
                reward_profile=self.legs.task.reward_profile,
                gait=self.legs.task.gait.name,
                gait_hz=self.legs.task.gait.hz,
                stance_duty=self.legs.task.gait.duty,
                control_t=times[::self.env.cfg.decimation],
                control_joint_names=robot.JOINT_NAMES,
                control_joint_state_source="Pre-observation simulator state including both passive wheels",
                leg_names=robot.LEGS,
                wheel_joint_names=tuple(robot.JOINT_NAMES[j] for j in robot.WHEEL_INDICES),
                contact_body_names=BODIES,
                control_time=(
                    "control_t and control_phase at observation. clock_* uses command_phase. "
                    "q_cmd holds the controller target over five solver steps. "
                    "contact_after, reward, next_* and termination flags follow five solver steps."
                ),
                action_contract=ACTION_CONTRACT,
                action_semantics=(
                    "actor_action: normalized policy output, action_requested: controller request, "
                    "action_applied: bounded action. For policy lanes, "
                    "q_cmd = action_home_rad + action_scale_rad * action_applied."
                ),
                action_home_rad=self.legs.task.action_home.cpu().numpy(),
                action_scale_rad=self.legs.task.scale.cpu().numpy(),
                obs_proprio_field_names=(
                    "linear_velocity_body", "angular_velocity_body_x0.2", "projected_gravity",
                    "sin_joint_offset", "joint_velocity_x0.05", "previous_action",
                    "phase_sin_cos", "waypoint_command",
                ),
                obs_proprio_field_widths=(3, 3, 3, 14, 14, 12, 2, 5),
                obs_terrain_layout=(
                    f"4 x {side} x {side} samples at yaw-local offsets from foot positions, "
                    "clamp(root_z - terrain_z - 0.4, -1, 1), m"
                ),
                obs_terrain_patch_xy_m=patch.cpu().numpy(),
                obs_normalization=(
                    "actor_input_normalized = concat(obs_norm(actor_proprio), "
                    "extra_norm(concat(actor_terrain, actor_foothold_xy_m)))"
                ),
                obs_foothold_frame="Fixed or FPM scan centres relative to the base in the yaw-aligned frame, metres",
                projected_gravity=-rotation[:, 2, :],
                joint_names=robot.ACTUATED_JOINT_NAMES,
                cmd_t=times,
                joint_t=times,
                imu_t=times,
                limited=limited,
                command_limited=command_limited,
                saturated=saturated,
                joint_range_rad=joint_range,
                ctrl_range_rad=model.actuator_ctrlrange,
                actuator_force_range=model.actuator_forcerange,
                joint_force_range_nm=joint_force_range,
                joint_limit_tolerance_rad=JOINT_LIMIT_TOL_RAD,
                force_limit_tolerance=FORCE_LIMIT_TOL,
                torque_kind="solver",
                torque_source="MuJoCo Warp qfrc_actuator at the actuated hinge DOFs, N m",
                rpy=rpy,
                gyro_frame="body",
                accel=accel,
                accel_frame="body",
                gravity_removed=True,
                imu_kind="sim_truth",
                imu_source=(
                    "Base free-joint quaternion (ZYX roll/pitch/yaw, body relative to world), "
                    "body angular qvel, and world linear qacc at base origin rotated to body. "
                    "This kinematic acceleration equals ideal specific force plus gravity in body coordinates."
                ),
                sample_time="Episode seconds at the start of the solved 4 ms substep",
                event_t=np.nan if event_t is None else event_t,
                contact_leg=contact_leg or "",
            )

        # Pose and gyro are pre-solve samples, so the impact tick itself is
        # still pre-impact. Exclude subsequent ticks of that control interval.
        count = end if event_t is None else round(event_t / self.env.physics_dt) + 1
        tilt = np.rad2deg(np.arccos(np.clip(rotation[:count, 2, 2], -1.0, 1.0)))
        onset = np.flatnonzero(tilt >= 20.0)
        return dict(
            peak_tilt_deg=float(tilt.max()),
            first_tilt20_s=float(times[onset[0]]) if onset.size else None,
            min_height_m=float(data["root_pos_world_m"][:count, 2].min()),
            peak_roll_pitch_rate_rad_s=float(np.linalg.norm(data["gyro"][:count, :2], axis=1).max()),
            joint_tracking_rms_rad=float(np.sqrt(np.mean((data["q"][:count] - data["q_cmd"][:count]) ** 2))),
        )
