# Toy Trot mixed distillation, adapted from ChRis98Wang/forget-me-not eac8f39.
"""Direct position control on the Toy Lab 3.1 backend, without the TGI reward loop.

Import only after resolving the Toy checkout. The standalone student has no
dependency on this module. Keep terminal conditions in sync with Task.reward.
"""
import json
from types import SimpleNamespace

import torch

from qyro_t1.contacts import LegToyPeaks
from qyro_t1.lab_env import LabEnv
from qyro_t1.leg_control import LegControl
from t1 import leg_ik, waypoints, world_reference
from t1.course import FINISH
from t1.sim import SUBSTEPS

from .distill_course import domain_mix, episode_seconds, gait_name


# Relative to BASELINK the near edge is 1.15 m or 1.65 m, respectively.
SQUARE_SETBACK_M = .45
APPROACH_M = .50
APPROACH_SHARE = {"standard": 0., "mixed": .5, "approach": 1.}


class StudentLabEnv(LabEnv):
    """Toy has a process-wide deploy mix. Lab allows one active scene per process."""
    full_probability = .75

    @torch.no_grad()
    def install_mix(self, seed, count, seconds, *, initial):
        """Keep the Lab context, solver, contact decoder and graph-owned arrays alive."""
        from qyro_t1.lab_layout import install_layout
        from t1.dynamics import DeployDynamics
        from t1.feedback import Feedback
        from t1.course import fields, layout
        from t1.foothold_safety import refresh_index
        from t1.task import ToyFootprint
        from t1.wheel_geometry import WheelGeometry

        if not self.resident_mix or seconds not in (18, 20, 22):
            raise ValueError("Expected a resident mixed student and a valid episode budget")
        wired = self.legs if initial else self.legs._wired
        cfg = wired.cfg
        self.max_episode_length = round(seconds / self.step_dt)
        if not initial:
            cfg.layout_seed = seed
            wired.settings = dict(wired.settings, seed=seed, toys=count)
            # Update the frozen actor's 9x9 scans, landing tests and risk
            # labels at their existing addresses. No old terrain may survive.
            task = wired.task
            task.toys = layout(seed, count, cfg.dr_profile, task.half_width, cfg.toy_shapes,
                               front_square=task.front_square)
            hm, _ = fields(task.toys, self.device, half_width=task.half_width, front_square=task.front_square)
            task.hm.h.copy_(hm.h)
            task.hm.support.copy_(hm.support)
            task.hm.toy_margin.copy_(hm.toy_margin)
            if task.toy_field is None:
                from t1.eth.field import GeometryField
                task.toy_field = GeometryField(hm.h.masked_fill(hm.h == 0, -1.), (hm.ox, hm.oy), hm.res, window=5)
            else:
                task.toy_field.h.copy_(hm.h.masked_fill(hm.h == 0, -1.))
            same_fields = task.landing_clearance is None or task.landing_clearance.refresh(task)
            task.toy_footprint = ToyFootprint(task.toys, self.device)
            task.wheel_geometry = WheelGeometry(task.toys, self.device)
            self.reuse_planner = refresh_index(task, self.device) and same_fields
            wired.fan = waypoints.FanSampler(seed, False, self.device, finish_lead_m=cfg.finish_lead_m,
                                            fan_fov_deg=cfg.fan_fov_deg)
        ids = install_layout(self.sim, wired.task.toys, cfg.toy_shapes,
                             capacity=getattr(self, "resident_capacity", 80))
        if len(ids) != count or len(set(ids)) != count or count > wired.episodes.num_toys:
            raise ValueError("Invalid mixed contact map")
        wired.toy_indices.fill_(-1)
        wired.toy_indices[torch.tensor(ids, device=self.device, dtype=torch.long)] = torch.arange(
            count, device=self.device)
        if not initial:
            # The pose guard caches geom centres and radii. Re-read the updated
            # model before drawing a reset, on the same seed as a cold layout.
            wired.dynamics = DeployDynamics(self.sim, seed=seed, paired=False,
                                            episode_ticks=self.max_episode_length * SUBSTEPS)
            wired.feedback = Feedback(wired.initial[7:].index_select(0, wired.actuated),
                                      self.num_envs, self.device, seed, False)
            self.legs._observed = None
            self.legs.external_block.zero_()

    def reset(self, mask=None, *, ids=None):
        # DeployDynamics samples on the host side of the reset graph. Scope
        # the override to that call, including partial and fault resets.
        from t1 import dynamics
        previous = dynamics.WEAK_SHARE
        try:
            dynamics.WEAK_SHARE = 1. - self.full_probability
            return super().reset(mask, ids=ids)
        finally:
            dynamics.WEAK_SHARE = previous


class JointControl(LegControl):
    """Reuse the Lab-initialized model views, contact buffers and DR machinery."""

    sensor_history = None
    collect_leg_peaks = False
    collect_body_peaks = False
    _housing_peaks = None
    _sole_peaks = None
    _fork_capture = None
    start_mode = "standard"
    direct_fan = False
    setback_m = 0.
    rear_limit = -.30
    # Optional Toy evaluator instrumentation. Never enable for training.
    foot_observer = None
    student_only = False
    student_commands = None

    def __init__(self, wired, labels, *, terrain=False, contact=False, foothold=False):
        # LabEnv has already wired the device buffers and contact callback.
        # Retain their owners. Mutable episode state is initialized on reset.
        self._wired = wired
        self.labels = labels
        self.foothold_labels = foothold
        self.terrain_labels, self.contact_labels = terrain, contact
        self.risk = None
        self.fast_distill = False
        self.label_graph = None
        self.pending_plan = None
        self.last_reset_ids = None
        lo, hi = leg_ik.limits(wired.lo)
        self.lo = torch.maximum(wired.lo, lo.flatten())
        self.hi = torch.minimum(wired.hi, hi.flatten())

    def __getattr__(self, name):
        return getattr(self._wired, name)

    def configure_starts(self, mode, seed, *, front_square=False):
        """Set the layout's physical start distribution outside all graph captures."""
        from t1.domain import sub_seed

        if front_square and self.spawns is not None:
            raise ValueError("In-course spawns are incompatible with the Toy front square")
        self.direct_fan = front_square and getattr(self.task.gait, "name", None) == "trot"
        self.start_mode = mode
        self.setback_m = SQUARE_SETBACK_M if front_square else 0.
        self.rear_limit = -.30 - self.setback_m
        if mode == "mixed":
            # An independent stream keeps phase, DR, navigation and teacher
            # assignment draws unchanged. Only reset lanes get a new draw.
            self.start_rng = torch.Generator(device=self.device).manual_seed(sub_seed(seed, "approach"))
            self.rear_limit = self.phase.new_full((self.n,), self.rear_limit)
        elif mode == "approach":
            self.rear_limit -= APPROACH_M
        elif mode != "standard":
            raise ValueError("Expected standard, mixed or approach start mode")

    def reset(self, env_ids=None):
        self.pending_plan = None
        if env_ids is None or isinstance(env_ids, slice):
            ids = torch.arange(self.n, device=self.device)
            env_ids = ids if env_ids is None else ids[env_ids]
        self.last_reset_ids = env_ids
        if self.sensor_history is not None:
            self.sensor_history.reset(env_ids, self.feedback)
        self.did_reset = True
        if self.start_mode == "standard" and not self.setback_m:
            return super().reset(env_ids)
        offset = self.setback_m + (APPROACH_M if self.start_mode == "approach" else 0.)
        if self.start_mode == "mixed":
            draw = torch.rand(len(env_ids), device=self.device, generator=self.start_rng)
            offset = self.setback_m + (draw < APPROACH_SHARE["mixed"]) * APPROACH_M
            self.rear_limit[env_ids] = -.30 - offset
        # Supply a per-reset batch of nominal poses *before* the normal DR
        # pose guard, feedback refresh and fan waypoint draw. The original
        # home pose and the graph-owned qpos buffer keep their addresses.
        poses = self._wired.initial.expand(len(env_ids), -1).clone()
        poses[:, 0] -= offset
        self.initial = poses
        try:
            super().reset(env_ids)
        finally:
            del self.initial
        if self.direct_fan:
            self.route[env_ids] = clear_waypoint(self.route[env_ids])

    def sync_target(self, ids=None):
        # Start the physical delay line from the same fixed stance on both
        # eval arms. No teacher reference is injected into the first action.
        if ids is None:
            ids = slice(None)
        home = self.feedback.home
        self._lab_ctrl[ids] = home
        self.feedback.previous_target[ids] = home

    @torch.no_grad()
    def plan_inputs(self):
        """Reuse the camera pose for feedback, preserving Lab's post-reset sample."""
        before = self.state()
        if self.feedback is None:
            return before, before
        if self._observed is None:
            self._observed = self.feedback.observe(before)
        return self._observed, before

    def apply_actions(self):
        super().apply_actions()
        if self._fork_capture is not None:
            from .fork_actions import capture_wrench
            capture_wrench(self)

    def process_actions(self, angles):
        if self.student_only:
            if self.labels or self.pending_plan is not None or self.student_commands is None:
                raise RuntimeError("Student-only scene cannot accept teacher plans or unverified actions")
            self.student_commands.consume(angles)
        self.did_reset = False
        self.last_reset_ids = None
        pending, self.pending_plan = self.pending_plan, None
        self.before = self.state() if pending is None else pending[0]
        if pending is None:
            self.policy_state()
        self._observed = None
        # The student decoder already applies the verified actuator bounds.
        self.target = angles if self.student_only else angles.clamp(self.lo, self.hi)
        if self.labels:
            from .distill_teacher import encode_command
            # Only the frozen teacher reads these buffers. Carry its plan
            # from the true pre-step pose, as in the original Task.reward.
            self.held = (world_reference.prepare(self.task, self.before, self.phase, self.held, route=self.route)
                         if pending is None else pending[1])
            self.prev = encode_command(self, self.target)
        self._commands = self.feedback.command_sequence(self.target)
        self.episodes.begin_step()
        self._leg_peaks = LegToyPeaks() if self.collect_leg_peaks or self.collect_body_peaks else None
        if self._housing_peaks is not None:
            self._housing_peaks.zero_()
        if self._sole_peaks is not None:
            self._sole_peaks.zero_()
        self.wheel_labels.begin_step()
        self.substep = 0
        self.accum = 0.

    def sample_forces(self):
        if self.sensor_history is not None and self.substep in (3, 4):
            self.sensor_history.record(self)
        # Both replay and ordinary stepping populate the same Warp buffers.
        # Keep per-leg supervision independent of per-toy event debouncing.
        self.episodes.observe_peaks(self.fast_contacts.toy_peaks)
        if self._leg_peaks is not None:
            self._leg_peaks.observe_peaks(self.fast_contacts.body_peaks)
        return self.fast_contacts.forces.clone()

    def foot_support(self, forces):
        # Match the teacher's 2 N rule. Only the bottom sector of a rear
        # wheel can support it. The fourth solver channel records toy hits.
        contact, _ = self.wheel_labels.finish_step(forces, SUBSTEPS)
        return contact.bool()

    @torch.no_grad()
    def _label_step(self, before, after, held, contact_s):
        """Training labels only. The scene, its maps and the risk head are frozen."""
        targets = {}
        if self.foothold_labels:
            from .distill_aux import foothold_label
            delta, valid = foothold_label(held, before[1])
            targets.update(foothold_delta=delta, foothold_valid=valid)
            if getattr(self, "adaptive_labels", False):
                measured = self.task.feet(after)[..., :2]
                if getattr(self, "student_landing_labels", False):
                    # Never reconstruct the actual contact from a possibly
                    # invalid teacher target. Labels are captured before reset.
                    targets["measured_world_xy"] = measured
                targets["landing_error_world"] = measured - held[..., :2]
                targets["landing_rotation"] = after[1][..., :2, :].clone()
                if getattr(self, "spatial_v2", False):
                    targets["candidate_world"] = held[..., :2].clone()
        if self.terrain_labels or self.contact_labels:
            from .distill_teacher import supervision_targets
            targets.update(supervision_targets(
                self.task, before, after, {"toy_contact_s": contact_s}, terrain=self.terrain_labels,
                contact=self.contact_labels, risk=self.risk, fast=self.fast_distill,
            ))
        return targets

    def finish_step(self):
        sample = self.accum + self.sample_forces()
        forces = sample[..., :3] / SUBSTEPS
        after = self.state()
        p, rotation = after[:2]
        fall = (p[:, 2] < .205) | (rotation[:, 2, 2] < .62)
        outside = (p[:, 1].abs() > self.task.half_width - .14) | (p[:, 0] < self.rear_limit)
        goal = (p[:, 0] > FINISH + .22) & ~outside & ~fall
        timeout = self._env.episode_length_buf >= self._env.max_episode_length
        done = goal | fall | outside | timeout
        dx = p[:, 0] - self.before[0][:, 0]
        episode = self.episodes.finish_step(dx)
        self.info = dict(**episode, step_dx_m=dx, goal=goal, outside=outside & ~fall, fall=fall,
                         timeout=timeout & ~(fall | outside | goal),
                         target_blocked=torch.zeros_like(done))
        if getattr(self, "motion_k", False):
            # Match Task.reward before waypoints.advance or Lab auto-reset.
            # Measure both endpoints against the same pre-action fan waypoint.
            if self.route is None:
                raise RuntimeError("K motion requires a fan waypoint")
            target = self.route[:, :2]
            self.info["step_closing_m"] = ((target - self.before[0][:, :2]).norm(dim=-1)
                                           - (target - p[:, :2]).norm(dim=-1))
        if getattr(self, "adaptive_labels", False):
            # Snapshot before Lab auto-reset. No physical truth enters policy inputs.
            self.info["measured_q"] = after[4].index_select(1, self.actuated)
            self.info["foot_contact"] = self.foot_support(forces)
        if self._leg_peaks is not None:
            if self.collect_body_peaks:
                # Final substep has been sampled. Keep peaks through Lab autoreset.
                self.info["foot_toy_peak_n"] = self._leg_peaks.foot_peaks()
                peaks, self.wheel_peak_n, self.body_peak_n = self._leg_peaks.finish_step(include_body=True)
                if self._housing_peaks is not None:
                    # Keep tire-only metrics unchanged and own the combined snapshot.
                    self.wheel_assembly_peak_n = torch.maximum(self.wheel_peak_n, self._housing_peaks)
            else:
                peaks = self._leg_peaks.finish_step()
            self.info["leg_toy_peak_n"] = peaks
        next_phase = self.task.advance(self.phase)
        if getattr(self, "_sole_peaks", None) is not None:
            # Own all five substeps before the next action clears graph storage.
            toy, surface = self._sole_peaks[:, :2].clone().unbind(1)
            feet = self.task.feet(after)
            self.info.update(sole_toy_peak_n=toy, sole_surface_peak_n=surface,
                             sole_xy=feet[..., :2].clone())
            if self._sole_peaks.shape[1] == 3:
                # The command and the old waypoint generated this transition.
                # Lab may replace phase, qpos and route in its very next call.
                from .rl_gait_reward import snapshot
                self.info["gait_sample"] = snapshot(
                    next_phase, self._sole_peaks[:, 2] / SUBSTEPS, feet, p, rotation,
                    (after[4] - self.before[4]).index_select(1, self.actuated),
                    self.info["step_closing_m"])
        if self.foot_observer is not None:
            self.info.update(self.foot_observer(self, after, forces, sample[:, :4, 3] > 0))
        if self.foothold_labels or self.terrain_labels or self.contact_labels:
            inputs = self.before, after, self.held, episode["toy_contact_s"]
            self.info.update(self._label_step(*inputs) if self.label_graph is None
                             else self.label_graph.run(self._label_step, *inputs))
        # Lab checks finite reward/forces before auto-reset. Expose invalid
        # state to its quarantine path even though we never optimize reward.
        sentinel = self.qpos.sum(-1) * 0. + self.qvel.sum(-1) * 0.
        self.transition = dict(done=done, forces=forces, reward=sentinel)
        self.phase = next_phase
        self.route = waypoints.advance(self.route, after, finish_lead_m=self.task.finish_lead_m,
                                       fan_fov_deg=self.task.fan_fov_deg)
        if self.direct_fan:
            self.route = clear_waypoint(self.route)
        return done


def clear_waypoint(route):
    """Keep the fan ray but shorten interior targets to a clear grid line.

    Front-square toys are contained *strictly* inside their individual cells.
    This fixed lattice is independent of the layout, active density and contacts.
    Preserve the route key, origin and final guide. Locked targets are idempotent.
    """
    from t1.course import SQUARE_START
    pitch = (FINISH - SQUARE_START) / 16
    x, y, yaw, ox, oy, key = route.unbind(-1)
    cell = ((x - SQUARE_START) / pitch + 1.e-5).floor()
    edge = SQUARE_START + pitch * cell
    interior = (x >= SQUARE_START) & (x <= FINISH)
    gx = torch.where(interior, edge, x)
    gy = torch.where(interior, oy + (y - oy) * ((gx - ox) / (x - ox).clamp_min(1.e-5)), y)
    return torch.stack((gx, gy, yaw, ox, oy, key), -1)


def scene(args, seed, toys, teacher, *, resident=None):
    rl_only = getattr(args, "rl_only", False)
    if rl_only and (args.eval or teacher is not None or getattr(args, "foothold_weight", 0.)):
        raise ValueError("RL finetuning must not construct a teacher or request teacher labels")
    if args.eval and args.eval_teacher != (teacher is not None):
        raise ValueError("Evaluation scene controller mismatch")
    # Toy's standalone teacher evaluator can override the shared deadline for
    # paired runs. Construct Lab with the budget before drawing any DR pulses.
    schedule = getattr(args, "progressive_timeout", False)
    seconds = getattr(args, "episode_seconds", None)
    if seconds is None:
        seconds = episode_seconds(toys, schedule)
    settings = getattr(teacher, "settings", {})
    speed = settings.get("speed", getattr(args, "teacher_speed", .2))
    gait = gait_name(speed, settings.get("gait", getattr(args, "student_gait", None)))
    if gait == "trot" and (teacher is not None or not (rl_only or args.eval)):
        raise ValueError("Slow Trot is a student-only clock")
    adaptive = getattr(args, "adaptive_speed", None)
    if adaptive is None:
        adaptive = getattr(teacher, "adaptive_speed", False)
    start_mode = getattr(args, "start_mode", None) or "standard"
    if start_mode not in APPROACH_SHARE:
        raise ValueError("Expected standard, mixed or approach start mode")
    cfg = SimpleNamespace(device=args.device, num_envs=args.num_envs, out=args.out, start_mode=start_mode,
                          dr_profile="deploy", waypoint_mode="fan", gait=gait,
                          front_square=getattr(args, "front_square", False),
                          teacher_v2=getattr(teacher, "teacher_v2", False),
                          teacher_speed=None if gait == "trot" else speed,
                          adaptive_speed=adaptive, episode_seconds=seconds,
                          toy_shapes=getattr(args, "toy_shapes", None) or getattr(teacher, "toy_shapes", "classic"),
                          finish_lead_m=getattr(args, "finish_lead_m", .15),
                          fan_fov_deg=getattr(args, "fan_fov_deg", 112),
                          contact_cone=getattr(args, "contact_cone", "pyramidal"),
                          limit_n=.5, continue_on_contact=True, lab_graph=args.lab_graph)
    if gait == "trot":
        from .rl_clock import SLOW, STRIDE
        if not cfg.front_square:
            raise ValueError("Direct Trot requires the front square")
        cfg.direct_clock = dict(SLOW, direct_stride=STRIDE)
    progressive = getattr(args, "progressive_dr", False)
    full, heavy = domain_mix(toys, progressive)
    mixed = getattr(args, "mixed_layout", None)
    if mixed is not None:
        if (args.eval or (teacher is None and not rl_only) or not progressive or args.vision_dr != "v25"
                or toys != mixed.toys or not (0. <= mixed.full <= 1. and 0. <= mixed.heavy <= 1.)):
            raise ValueError("Invalid mixed training layout or domain probabilities")
        full, heavy = mixed.full, mixed.heavy
    if getattr(args, "full_share", None) is not None:
        full = args.full_share
        if not args.eval or not 0. <= full <= 1.:
            raise ValueError("Physical mix override requires evaluation and a probability")
    if getattr(args, "eval_full_dr", False):
        if (not args.eval or full != 1. or args.vision_dr != "v25"
                or args.eval_teacher != (teacher is not None)):
            raise ValueError("Full DR requires separate teacher or autonomous student evaluation")
        heavy = 1.
    cfg.resident_mix = mixed is not None
    cfg.resident_capacity = getattr(args, "resident_capacity", 80)
    if resident is not None and not cfg.resident_mix:
        raise ValueError("Only mixed students may reuse a Lab scene")
    env = StudentLabEnv(cfg, seed, toys, warming=False) if resident is None else resident
    try:
        if getattr(env.legs.task, "teacher_v2", False) != cfg.teacher_v2:
            raise ValueError("Cannot switch teacher planner in a resident Lab scene")
        if getattr(env.legs.task, "front_square", False) != cfg.front_square:
            raise ValueError("Cannot switch Toy geometry in a resident Lab scene")
        if cfg.resident_mix and getattr(env, "resident_capacity", 80) != cfg.resident_capacity:
            raise ValueError("Cannot change resident capacity after scene creation")
        if cfg.resident_mix:
            env.install_mix(seed, toys, seconds, initial=resident is None)
        if getattr(env, "contact_cone", "pyramidal") != cfg.contact_cone:
            raise ValueError(f"Update the Toy C-DR checkout for the requested {cfg.contact_cone} contact cone")
        if (env.max_episode_length != round(seconds / env.step_dt)
                or getattr(env.legs.task, "finish_lead_m", None) != cfg.finish_lead_m
                or getattr(env.legs.task, "fan_fov_deg", None) != cfg.fan_fov_deg
                or getattr(env.legs.task, "toy_shapes", "classic") != cfg.toy_shapes
                or getattr(env.legs.task, "adaptive_speed", False) != adaptive
                or env.legs.settings.get("gait", "trot") != cfg.gait
                or env.legs.settings["speed"] != speed):
            raise ValueError("Update the Toy C-DR checkout for matching deadline, waypoint, toy shapes and gait")
        if gait == "trot":
            actual = env.legs.task.gait
            if (adaptive or env.step_dt != .02 or actual.stride != STRIDE or
                    dict(gait=actual.name, frequency=actual.hz, duty=actual.duty,
                         speed=actual.speed, lift=actual.lift) != SLOW):
                raise ValueError("Lab and fixed student clocks disagree")
        env.full_probability = full
        # The camera meshes are read-only and independent of the Toy layout.
        # Keep them on the training stream across map rebuilds, outside the policy.
        if not args.eval_teacher and getattr(args, "robot_mesh_dir", None) is not None:
            from .distill_robot_mesh import RobotMesh
            if getattr(args, "_robot_mesh", None) is None:
                args._robot_mesh = RobotMesh(env.sim.mj_model, args.robot_mesh_dir, args.device)
            env.robot_mesh = args._robot_mesh
        if resident is None:
            env.legs = JointControl(env.legs, teacher is not None,
                                    terrain=(not args.eval and args.terrain_weight > 0
                                             and not getattr(args, "spatial_v2", False)),
                                    contact=not args.eval and args.risk_weight > 0,
                                    foothold=not args.eval and getattr(args, "foothold_weight", 0.) > 0)
            env.legs.student_only = args.eval and not args.eval_teacher
            if teacher is not None:
                teacher.bind(env.legs)
        # Physical motion and new ToF frames consume the original episode budget.
        env.legs.configure_starts(cfg.start_mode, seed, front_square=cfg.front_square)
        wheel_assembly = getattr(args, "wheel_assembly", False)
        if wheel_assembly and resident is None:
            env.legs._housing_peaks = env.legs.fast_contacts.enable_wheel_assembly(env.sim.mj_model)
        if wheel_assembly != (env.legs._housing_peaks is not None):
            raise ValueError("Cannot change wheel assembly collection on a resident Lab graph")
        sole = getattr(args, "collect_sole", getattr(args, "action_risk_multistep", False))
        guide = getattr(args, "gait_guidance", False)
        if guide and (not rl_only or not sole or gait not in ("trot", "trot-precision")):
            raise ValueError("Gait guidance requires standalone Trot RL with sole measurements")
        if guide:
            env.legs.motion_k = True  # step_closing_m is needed even on the first direct Lab step
        if sole and resident is None:
            enable = env.legs.fast_contacts.enable_sole_peaks
            env.legs._sole_peaks = enable(ground_load=True) if guide else enable()
        if sole != (env.legs._sole_peaks is not None):
            raise ValueError("Cannot change sole contact collection on a resident Lab graph")
        if sole and guide != (env.legs._sole_peaks.shape[1] == 3):
            raise ValueError("Cannot change gait load collection on a resident Lab graph")
        env.legs.collect_body_peaks = rl_only or args.eval or getattr(args, "mix_i", False) or wheel_assembly
        if getattr(args, "mix_i", False):
            from . import mix_i_dr
            dynamics = env.legs.dynamics
            dynamics.base_com_m = mix_i_dr.BASE_COM_M
            dynamics.payload_kg = mix_i_dr.PAYLOAD_KG
            dynamics.motor_scale = mix_i_dr.MOTOR_SCALE
            env.legs.sensor_history = mix_i_dr.SensorHistory(env.legs, seed)
        env.reset()
        if args.out:
            from t1.domain import manifest
            from . import lab_tof
            path = args.out / "dr_resolved.json"
            if progressive or schedule:
                path = args.out / f"dr_resolved_{toys}.json"
            if mixed is not None:
                path = args.out / f"dr_resolved_{mixed.phase}_{toys}.json"
            if mixed is not None or not path.exists():
                dr = manifest(env, "deploy", seed, toys, stage="eval" if args.eval else "train")
                geometry = getattr(args, "vision_geometry", {"renderer": "warp_toy_bvh"})
                vision = lab_tof.describe(args.vision_dr, renderer=geometry["renderer"])
                if not args.eval_teacher and geometry["renderer"] == "warp_toy_mesh":
                    vision["geometry"] = "Triangle floor and toys"
                    if "robot_mesh_sha256" in geometry:
                        vision["geometry"] += " with exposure-aligned 16 T1 limb STLs, excluding camera housing"
                        vision["robot_mesh_sha256"] = geometry["robot_mesh_sha256"]
                vision["active"] = not args.eval_teacher
                dr.update(task="toys-distill", vision=vision, eval_full_dr=getattr(args, "eval_full_dr", False),
                          start_mode=cfg.start_mode, approach_offset_m=APPROACH_M,
                          front_square=cfg.front_square, start_setback_m=env.legs.setback_m,
                          approach_probability=APPROACH_SHARE[cfg.start_mode],
                          episode_seconds=seconds, finish_lead_m=cfg.finish_lead_m, contact_cone=cfg.contact_cone,
                          fan_fov_deg=cfg.fan_fov_deg, toy_shapes=cfg.toy_shapes, teacher_speed=speed, gait=cfg.gait,
                          adaptive_speed=adaptive, teacher_only=args.eval_teacher, continue_on_contact=True)
                if gait == "trot":
                    dr.update(experiment="V5-Direct", gait_hz=actual.hz, stance_duty=actual.duty,
                              stride_m=actual.stride, lift_m=actual.lift, control_dt_s=env.step_dt,
                              physics_dt_s=float(env.sim.mj_model.opt.timestep),
                              substeps=SUBSTEPS, student_only=True, teacher_fraction=0.,
                              waypoint_rule="front_square_gridline_v1")
                if cfg.teacher_v2:
                    dr.update(teacher_v2=True, teacher_trained_toy_shapes=teacher.trained_toy_shapes,
                              teacher_contact_cone=teacher.contact_cone, teacher_init_iteration=teacher.init_iteration)
                if not args.eval_teacher and getattr(args, "sync_read", False):
                    from .distill_navigation import describe
                    dr["student_navigation_dr"] = describe(getattr(args, "packet_dr", False))
                    vision["timing"] = "exposure timestamp, skip duplicate and frozen frames"
                dr["domains"].update(weak_episode_share=1. - full, full_episode_share=full)
                if mixed is not None:
                    dr["mixed_phase"] = mixed.phase
                if args.vision_dr == "v25":
                    dr["vision"].update(light_probability=1. - heavy, heavy_probability=heavy)
                    if args.eval and not args.eval_teacher:
                        dr["vision"]["heavy_strength_at_reset"] = 1.
                if getattr(args, "mix_i", False):
                    mix_i_dr.describe(dr)
                path.write_text(json.dumps(dr, indent=2, allow_nan=False))
            if mixed is not None or progressive or schedule:
                (args.out / "dr_resolved.json").write_text(path.read_text())
        return env
    except BaseException:
        env.close()
        raise
