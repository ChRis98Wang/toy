"""Online dataset aggregation and evaluation on the same deploy-randomized scenes."""
import math

import numpy as np
import torch

from .distill_frames import DepthFrames
from .distill_navigation import NavigationBias, NavigationPackets
from .distill_policy import student_observation
from .distill_protocol import SPATIAL_ACTOR
from .distill_speed import SampleClock, StaticGraph
from .train import _local_step, _sample_action


def _gentle_checks(info, goals):
    return goals & (info["episode_toy_events"] <= 2), goals & (info["episode_peak_toy_force_n"] <= 60.)


def _gentle(info, goals):
    events_ok, peak_ok = _gentle_checks(info, goals)
    return events_ok & peak_ok


def traversal_reward(info, *, impact=False, motion_k=False):
    """Reward the executed transition before Lab resets."""
    progress = info["step_dx_m"]
    if motion_k:
        # Keep the original PPO scale and the raw X displacement for telemetry.
        progress = .8 * info["step_closing_m"] + .2 * progress
    # Independently charge each actual >60 N transition, including repeated
    # impacts within a single toy event. No predicted risk or teacher label.
    cost = .10 * (info["leg_toy_peak_n"].amax(-1) > 60.) if impact else 0.
    return (5. * progress - .005 + 4. * info["goal"]
            + 2. * _gentle(info, info["goal"]) - 4. * info["fall"]
            - 3. * info["outside"] - 2. * info["timeout"]
            - .25 * info["toy_events"] - .20 * info["toy_event_severity_delta"]
            - .5 * info["toy_contact_s"] - cost)


_TOTALS_WIDTH = 12


def episode_totals(info, mask):
    goals = info["goal"] & mask
    events = info["episode_toy_events"]
    peak = info["episode_peak_toy_force_n"]
    events_ok, peak_ok = _gentle_checks(info, goals)
    # Reduce all flags together, including the two marginal pass counts.
    # Their intersection is the original gentle count. Keep the first ten
    # totals in the same order for evaluators and old recorded rollouts.
    flags = torch.stack((mask, goals, goals & (events == 0), events_ok & peak_ok,
                         mask & info["fall"], mask & info["outside"], mask & info["timeout"],
                         mask & info["numeric_reset"], events_ok, peak_ok))
    counts = flags.flatten(1).sum(1)
    sums = torch.stack(((mask * events).sum(), (mask * peak).sum()))
    return torch.cat((counts[:8], sums, counts[8:]))


_TERMINAL_FIELDS = ("goal", "fall", "outside", "timeout", "numeric_reset",
                    "episode_toy_events", "episode_peak_toy_force_n")


def _terminal_totals(rows, like, explore=None):
    if not rows:
        size = 2 if explore is None else 4
        return torch.zeros(size, _TOTALS_WIDTH, device=like.device), torch.zeros(4, device=like.device)
    done, demos, full, records = zip(*rows)
    done, demos = torch.stack(done), torch.stack(demos)
    info = {key: torch.stack([r[key] for r in records]) for key in _TERMINAL_FIELDS}
    student = done & ~demos
    masks = [student, done & demos]
    if explore is not None:
        masks.extend((student & ~explore, student & explore))
    totals = torch.stack([episode_totals(info, mask) for mask in masks])
    strong = student & torch.stack(full)
    goals = strong & info["goal"]
    return totals, torch.stack((strong.sum(), goals.sum(), _gentle(info, goals).sum(),
                                (strong & info["timeout"]).sum()))


def report(totals):
    n, goals, clean, gentle, falls, outside, timeout, faults, events, peak, *checks = totals.tolist()
    # Old ten-field totals cannot distinguish the three failure modes.
    failures = {}
    if checks:
        events_ok, peak_ok = checks
        failures = dict(arrival_events_only=int(peak_ok - gentle),
                        arrival_peak_only=int(events_ok - gentle),
                        arrival_both=int(goals - events_ok - peak_ok + gentle))
    return dict(episodes=int(n), goals=int(goals), clean_goals=int(clean), gentle_goals=int(gentle),
                falls=int(falls), outside=int(outside), timeouts=int(timeout), faults=int(faults),
                goal_rate=goals / n if n else None, clean_goal_rate=clean / n if n else None,
                gentle_goal_rate=gentle / n if n else None, events_per_episode=events / n if n else None,
                mean_peak_n=peak / n if n else None, **failures)


def _physical_dr(legs):
    """Sample the live solver and delay line before the first step can reset any lane."""
    dynamics, feedback = legs.dynamics, legs.feedback
    mu = dynamics.sim.model.geom_friction[:, dynamics.floor, 0]
    extra = {}
    if getattr(legs, "sensor_history", None) is not None:
        delays = legs.sensor_history.lags + 20 * feedback.obs_ticks[:, None]
        extra.update(dr_imu_ms_mean=delays[:, 0].mean(), dr_encoder_ms_mean=delays[:, 1].mean(),
                     dr_payload_kg_max=dynamics.payload.amax())
    return dict(**extra, dr_physics_full_share=dynamics.intensity.eq(1.).float().mean(),
                dr_floor_mu_min=mu.amin(), dr_floor_mu_max=mu.amax(),
                dr_command_ms_mean=4 * feedback.cmd_ticks.float().mean(),
                dr_feedback_ms_mean=20 * feedback.obs_ticks.float().mean())


def _vision_dr(camera, control_steps):
    """The first exposure draws camera parameters, even after a map transition."""
    if camera.visual is None:
        return {}
    from .vision_dr import v25_progress

    p = camera.visual.episodes.params
    extra = {}
    if getattr(camera, "stress", None) is not None:
        extra.update(dr_tof_stress_share=float(camera.stress.selected.mean()),
                     dr_tof_mount_mm_max=float(np.abs(p["mount"]).max() * 1000),
                     dr_tof_pitch_deg_min=float(camera.pitch + p["pitch"].min()),
                     dr_tof_pitch_deg_max=float(camera.pitch + p["pitch"].max()))
    return dict(**extra, dr_vision_ramp=v25_progress(control_steps),
                dr_vision_heavy_share=float(p["heavy"].mean()),
                dr_vision_strength_mean=float(p["strength"].mean()),
                dr_vision_delay_ms_mean=float(p["latency"].mean() * 20))


def _exposure_stats(age, fresh, dt):
    """Report delivered image rate and age, counting held ticks only in the latter."""
    count = fresh.float().sum()
    return dict(dr_tof_fresh_hz=count / (fresh.numel() * dt),
                dr_tof_age_ms_mean=age.mean() * 1000., dr_tof_age_ms_max=age.amax() * 1000.,
                dr_tof_timeout_share=(age > .5).float().mean())


class Stream:
    """Keep memories and control authority across truncations, never across episodes."""

    wheel_risk = False
    rl_only = False
    gait_weight = None
    anticipate_toys = False

    def __init__(self, env, teacher, model, seed, vision_dr, *, demo_fraction=0., vision_seed_mode="layout",
                 heavy_probability=None, ppo=None, fast_distill=False, teacher_graph=False, fused_tof=False,
                 precision_distill=False, dagger_mse=False, rl_only=False):
        if rl_only and (teacher is not None or not fast_distill or teacher_graph or not ppo
                        or demo_fraction or precision_distill or dagger_mse or model is None):
            raise ValueError("RL finetuning requires only the student, packed observations and PPO")
        self.rl_only = rl_only
        self.dagger_mse = dagger_mse
        if dagger_mse and (teacher is None or model is None or ppo or demo_fraction or precision_distill):
            raise ValueError("Student-only sampling requires a labeling teacher and no demonstrations")
        self.env, self.teacher, self.model = env, teacher, model
        self.measure_forecast = False
        self.collect_leg_peaks = (rl_only or teacher is not None) and getattr(model, "future_risk", None) is not None
        if self.collect_leg_peaks:
            env.legs.collect_leg_peaks = True
        self.adaptive = (rl_only or teacher is not None) and getattr(model, "adaptive_distill", False)
        self.spatial_actor = getattr(model, "action_profile", None) == SPATIAL_ACTOR
        self.wheel_risk = getattr(getattr(model, "spatial_actor", None), "wheel_risk", False)
        if self.spatial_actor and getattr(model, "candidates", None) is not None:
            raise ValueError("Spatial Actor requires continuous joint actions only")
        if self.adaptive:
            env.legs.adaptive_labels = True
            env.legs.spatial_v2 = getattr(model, "candidates", None) is not None
        self.locked_candidates = bool(getattr(getattr(model, "candidates", None), "state_size", 0))
        self.sample_lock = self.locked_candidates and not getattr(model.candidates, "ablate", False)
        self.precision_distill = precision_distill
        self.fast = fast_distill
        self.clock = None
        self.teacher_graph = StaticGraph() if teacher_graph else None
        if self.fast:
            env.legs.fast_distill = True
            env.legs.label_graph = StaticGraph() if teacher_graph else None
        self.ppo = ppo
        self.ppo_lanes = None
        self.fade_distill = False
        if not rl_only and ppo is not None and (demo_fraction or teacher is None or model is None):
            raise ValueError("PPO requires autonomous students and a teacher for labels only")
        n = env.num_envs
        self.reset = torch.ones(n, device=env.device, dtype=torch.bool)
        self.no_reset = np.zeros(n, dtype=bool)
        self.takeover = torch.zeros_like(self.reset)
        self.rng = torch.Generator(device=env.device)
        self.demo_count = min(n - 1, round(n * demo_fraction))
        self.demo = torch.zeros_like(self.reset)
        self.vision_dr, self.vision_seed_mode, self.fused_tof = vision_dr, vision_seed_mode, fused_tof
        if model is not None:
            self.state = model.initial(n)
        self.start_layout(seed, heavy_probability, initial=True)

    @torch.no_grad()
    def start_layout(self, seed, heavy_probability, *, initial=False):
        """Begin new episodes in the same sampler. Keep the FMN storage, clear its history."""
        env, model = self.env, self.model
        n = env.num_envs
        if not initial:
            if not env.resident_mix:
                raise ValueError("Only mixed training can reset a resident sampler")
            if self.teacher_graph is not None:
                if not env.reuse_planner:
                    # Only this graph depends on the maximum number of toy
                    # footprints in a single cell. Solver and labels stay live.
                    self.teacher_graph = StaticGraph()
                else:
                    self.teacher_graph.validate_next = True
                env.legs.label_graph.validate_next = True
            self.reset.fill_(True)
            self.takeover.zero_()
            self.demo.zero_()
            if model is not None:
                self.state.zero_()
        self.failed_student = None
        self.teacher_check_in = 0
        self.teacher_reference_max_rad = None
        self.landing_air = None
        self.student_landing_state = None
        self.rng.manual_seed(seed + 301)
        # A fixed subset per layout keeps whole demonstration trajectories in
        # the data even after the hand-off. Never replace a student mid-episode.
        if self.demo_count and self.ppo_lanes is None:
            self.demo[torch.randperm(n, device=env.device, generator=self.rng)[:self.demo_count]] = True
        self.previous_pose = None
        self.navigation = None
        if model is not None:
            self.previous_q = model.home.expand(n, 12)
            # Episodes adds the lane index to its seed. Reserve 32 low bits
            # for lanes, so consecutive layouts cannot reuse a shifted batch.
            # Leave the map, physical DR and takeover generators unchanged.
            vision_seed_mode = self.vision_seed_mode
            if vision_seed_mode not in ("layout", "legacy"):
                raise ValueError("Unknown ToF seed mode")
            camera_seed = (int(seed) << 32) if vision_seed_mode == "layout" else seed
            self.robot_mesh = getattr(env, "robot_mesh", None)
            from .distill_camera import ToyCamera
            self.camera = ToyCamera(env.legs.task.toys, n, env.device, camera_seed, vision_dr=self.vision_dr,
                                    mesh=getattr(model, "sync_read", False), robot_mesh=self.robot_mesh,
                                    fused_tof=self.fused_tof)
            # Packed collection snapshots every new image before the next tick.
            self.camera.reuse_image = self.fast and (self.rl_only or self.teacher is not None)
            if getattr(model, "sync_read", False):
                # The packet model and cold-start history also apply to K,
                # even though its actor never selects or locks a candidate.
                packets = self.locked_candidates or self.spatial_actor
                self.camera.stationary_history = packets
                navigation = NavigationPackets if packets else NavigationBias
                self.navigation = navigation(seed, env.legs.dynamics.intensity)
            if getattr(env.legs, "sensor_history", None) is not None and self.camera.visual is not None:
                from .mix_i_dr import OpticalStress
                self.camera.stress = OpticalStress(n, env.device, camera_seed)
            if heavy_probability is not None and self.camera.visual is not None:
                self.camera.visual.episodes.light_probability = 1. - heavy_probability

    _student_commands = None

    def require_student_only(self):
        """Install the same guarded path for interactive and batched inference."""
        from .student_control import StudentCommands

        if self._student_commands is not None:
            raise RuntimeError("Student control already initialized")
        self._student_commands = self.env.legs.student_commands = StudentCommands(self)

    def control_audit(self):
        if self._student_commands is None:
            raise RuntimeError("No student control audit")
        return self._student_commands.audit()

    def set_rl_roles(self, seed, *, sampled=None):
        """Whole layouts of student control. Only sampled actions enter PPO."""
        from .mix_i import roles
        if not self.rl_only or self.teacher is not None or self.demo_count:
            raise RuntimeError("Unexpected teacher in standalone RL")
        self.takeover, self.ppo_lanes = roles(self.env.num_envs, "late", seed, self.env.device, sampled=sampled)
        self.wheel_impact = True
        self.stable_k = True  # record pre-noise means for the post-step trust check
        self.motion_k = self.env.legs.motion_k = True  # same fan progress across architectures

    def set_mix_i(self, active, seed):
        from .mix_i import roles
        if not (self.ppo and self.fast and self.precision_distill
                and (self.locked_candidates or self.spatial_actor)):
            raise ValueError("Mix I requires a locked or spatial actor, packed collection, precision and PPO")
        self.takeover, self.ppo_lanes = roles(self.env.num_envs, active.phase, seed, self.env.device)
        self.env.legs.student_landing_labels = self.locked_candidates
        self.env.legs.motion_k = getattr(self, "motion_k", False)
        self.demo_count = round(active.beta * self.env.num_envs)

    def graph_replays(self):
        return dict(teacher_graph_replays_this_iter=self.teacher_graph.replays if self.teacher_graph else 0,
                    label_graph_replays_this_iter=getattr(getattr(self.env.legs, "label_graph", None), "replays", 0))

    def _sensors(self, legs, measured, *, preview=False):
        _, rotation, _, omega, q, qd = measured
        command = legs.task.waypoint(measured, remaining=legs.remaining, route=legs.route)
        sensors = dict(
            proprio=student_observation(
                (rotation.transpose(-1, -2) @ omega[..., None]).squeeze(-1), -rotation[:, 2],
                q.index_select(1, legs.actuated), qd.index_select(1, legs.actuated),
                self.previous_q, legs.phase),
            command=self.navigation(command, preview=preview) if self.navigation is not None else command,
        )
        if getattr(legs, "sensor_history", None) is not None:
            legs.sensor_history.apply(sensors["proprio"], legs, preview)
        return sensors

    def _student(self, legs, measured, control_steps, *, state=None):
        obs = self._sensors(legs, measured)
        # Ground truth enters the renderer and auxiliary targets only.
        if state is None:
            state = legs.state()
        p, R, v = state[:3]
        reset = self.reset if legs.did_reset else self.no_reset
        if self.fast and legs.did_reset:
            cached = getattr(self.env, "last_auto_reset", None)
            if cached is not None and cached[0] is reset:
                reset = cached[1]
        if self.clock:
            self.clock.end("other")
        obs["depth"], obs["fresh"] = self.camera.capture(
            p, R, v, reset, control_steps, joints=state[4] if self.robot_mesh is not None else None)
        if self.clock:
            self.clock.end("camera")
        if getattr(self.model, "sync_read", False):
            obs["depth_age_s"] = self.camera.depth_age_s
        if self._student_commands is not None:
            # This exit also excludes true motion and all other training labels.
            return self._student_commands.predict(self, obs, self.camera.fresh_ids)
        if (self.rl_only or self.teacher is not None) and getattr(self.model, "replay_forecasts", False):
            # Own just the delivered rows before the in-place student step
            # overwrites the previous forecast. Never cache the learned projection.
            prior = self.model.window_probabilities(self.state).flatten(1)
            obs["risk_write"] = prior.index_select(0, self.camera.fresh_device_ids)
        selection = None
        lanes = getattr(self, "ppo_lanes", None)
        if lanes is not None and self.sample_lock:
            from .mix_i import PointPolicy
            selection = PointPolicy(lanes=lanes, rng=self.rng, record_distribution=self.rl_only)
            mean, self.state, obs["choice"] = self.model.sample_inplace(
                obs, self.state, self.camera.fresh_device_ids, selection=selection)
            selection.record(obs)
            obs["point_lift"] = selection.lift
        elif self.fast:
            mean, self.state, obs["choice"] = self.model.sample_inplace(obs, self.state, self.camera.fresh_device_ids)
        else:
            mean, self.state, obs["choice"] = _sample_action(self.model, obs, self.state, self.camera.fresh_ids)
        if getattr(self.model, "foot_memory", None) is not None and (self.rl_only or self.teacher is not None):
            # Own the read before the next in-place tick or lane reset.
            obs["foot_read"] = self.model.foot_memory.cached(self.state).clone()
            if self.spatial_actor or getattr(self.model, "candidates", None) is not None:
                # Snapshot the last synchronized odometry increment before reset.
                # The true pose is consumed only by the offline label builder.
                if selection is None:
                    core, _ = self.model._split_action_state(self.state)
                    increment = core[:, -3:]
                else:
                    # Identical to the synchronized history tail, directly
                    # from the candidate draw used by packed PPO replay.
                    increment = selection.step
                obs["query_pose"] = torch.cat((p[:, :2], R[:, :2, 0], increment), -1)
            if getattr(self.model, "risk_field", None) is not None:
                # The recurrent state is reset in-place after env.step. Own only
                # the delivered rows before that point, then convert to FP16.
                grid = self.model.risk_field_grid(self.state)
                obs["field_grid"] = grid.index_select(0, self.camera.fresh_device_ids).to(torch.float16)
                if self.model.risk_field.sweep is not None:
                    obs["field_cost"] = self.model.risk_field._last_cost
                if self.model.risk_field.control_mode == "future":
                    obs["field_features"] = self.model.risk_field._last_features.clone()
                    if getattr(self.model.spatial_actor, "map_history", False):
                        # The reader returns a fresh FP16 tensor each control tick.
                        obs["map_read"] = self.model.risk_field._last_map_read
                if "query_pose" not in obs:
                    obs["field_pose"] = torch.cat((p[:, :2], R[:, :2, 0]), -1)
        if self.clock:
            self.clock.end("student")
        pose = torch.cat((p, torch.atan2(R[:, 1, 0], R[:, 0, 0])[:, None]), -1)
        prior = self.previous_pose if self.previous_pose is not None else pose
        obs["motion"] = _local_step(prior, pose).masked_fill_(self.reset[:, None], 0.)
        self.previous_pose = pose
        if self.ppo is not None:
            from .distill_ppo import sample_action
            if getattr(self, "stable_k", False):
                # Normalized, pre-noise policy mean. This is a training label only.
                obs["issued_mean"] = mean.detach().clone()
            obs["action"], obs["logp"] = sample_action(mean, self.ppo.std, self.rng)
            if selection is not None:
                obs["logp"] += selection.logp
            if lanes is not None:
                obs["ppo_lane"] = lanes
                obs["action"] = torch.where(lanes[:, None], obs["action"], mean)
                if hasattr(self.model, "_slow_trot_v1"):
                    # Deterministic rows are excluded from PPO. Keep their stored
                    # density aligned with the actual latent for action audits.
                    from .distill_ppo import _log_prob
                    obs["logp"] = _log_prob(mean, obs["action"], self.ppo.std)
            # Never replace the PPO draw with the saturated physical target.
            mean = obs["action"]
        if getattr(self.model, "ik_alpha", 0.):
            return self.model.decode(mean, proprio=obs["proprio"], command=obs["command"]), obs
        return self.model.decode(mean), obs

    @torch.no_grad()
    def _step(self, control_steps, beta):
        legs = self.env.legs
        control = self._student_commands
        if control is not None:
            control.check(self)
            if beta is not None or legs.student_commands is not control:
                raise RuntimeError("Unexpected takeover schedule or detached student control")
        plan_pair = self.fast or (self.adaptive and self.locked_candidates)
        measured, before = legs.plan_inputs() if plan_pair else (legs.policy_state(), None)
        if self.model is not None:
            command, row = self._student(legs, measured, control_steps, state=before)
        else:
            row = {}
        if self.rl_only:
            if self.teacher is not None or beta != 0. or self.ppo_lanes is None:
                raise RuntimeError("RL requires student-only roles and zero takeover")
            row.update(takeover=self.takeover,
                       valid=~legs.external_block & torch.isfinite(command).all(-1))
            if hasattr(self.model, "training_value"):
                from .rl_critic import snapshot
                row["critic_state"] = snapshot(legs, before)
        elif self.teacher is not None:
            if self.clock:
                self.clock.end("other")
            if plan_pair:
                inputs = (measured, before, legs.prev, legs.phase, legs.held, legs.route,
                          legs.remaining, legs.external_block)
                if self.teacher_graph is None:
                    expert, lock, swing, agreement = self.teacher.plan_step(legs, *inputs)
                else:
                    expert, lock, swing, agreement = self.teacher_graph.run(
                        lambda *args: self.teacher.plan_step(legs, *args), *inputs)
                if self.teacher_check_in:
                    self.teacher_check_in -= 1
                    if self.teacher_check_in == 0:
                        self.teacher_reference_max_rad = self.teacher.verify_step(
                            legs, measured, before, expert, lock)
                legs.pending_plan = (before, lock)
                if self.locked_candidates or self.spatial_actor:
                    row["plan_consistent"] = agreement
            else:
                expert = self.teacher.angles(legs, measured)
            if self.clock:
                self.clock.end("teacher")
            if self.model is None:
                command = expert
            else:
                # Sample one controller per episode. Label student-visited
                # states with the teacher too, without switching mid-stride.
                if legs.did_reset and self.ppo is None and not self.dagger_mse:
                    draw = torch.rand(self.reset.shape, device=self.env.device, generator=self.rng)
                    use = draw < beta
                    if self.adaptive and self.failed_student is not None:
                        from .mix_g import reset_assist
                        helped = reset_assist(draw, beta, self.failed_student,
                                              student_led=getattr(self, "student_led", False))
                        self.extra_demos.add_((self.reset & helped & ~use).sum())
                        use = helped
                    self.takeover = torch.where(self.reset, use | self.demo, self.takeover)
                if not self.dagger_mse:
                    command = torch.where(self.takeover[:, None], expert, command)
                # Only supervision consumes the phase mask. Align with the
                # next-phase target computed by Teacher.angles.
                if not plan_pair:
                    stance, _, _ = legs.task.gait.clock(legs.task.advance(legs.phase))
                    swing = ~stance
                row.update(swing=swing, takeover=self.takeover, teacher=expert, valid=~legs.external_block & torch.isfinite(expert).all(-1))
        if self.clock:
            self.clock.end("other")
        if self.collect_leg_peaks and self.model.future_risk.windows is not None:
            # Keep the actual issued alarms, independent of replay and PPO epochs.
            forecasts = self.model.window_probabilities(self.state)
            row["issued_alarms"] = forecasts[:, 2:, :, 1] >= .10
            if self.spatial_actor:
                from .lead_warning import first_hard
                row["issued_lead80"] = first_hard(forecasts)
                if self.anticipate_toys:
                    row["issued_onsets"] = forecasts[:, 1:].float().diff(dim=1)
        if self.measure_forecast:
            # Capture the issued prediction before any terminal reset.
            read = (self.model.window_probabilities if self.model.future_risk.windows is not None
                    else self.model.risk_probabilities)
            row["issued_prob"] = read(self.state).clone()
        if getattr(self, "measure_field", False):
            rf_prob, rf_obs = self.model.risk_field_map(self.state)
            st = before if before is not None else legs.state()
            row["issued_field_prob"] = rf_prob.clone()
            row["issued_field_obs"] = rf_obs.clone()
            row["issued_field_pose"] = torch.cat((st[0][:, :2], st[1][:, :2, 0]), -1)
        if self.adaptive:
            # Snapshots of the issued action and actuator delay, before
            # autoreset. Both are training labels only.
            row["landing_command"] = command.clone()
            row["landing_delay_ticks"] = legs.feedback.cmd_ticks.clone()
        if control is not None:
            control.check(self)
            if control.pending is None:
                raise RuntimeError("No fresh student action")
        self.env.step(command)
        if control is not None and control.pending is not None:
            raise RuntimeError("Environment bypassed student action verification")
        if self.clock:
            self.clock.end("env")
        self.reset = row["done"] = legs.transition["done"]
        if self.ppo is not None:
            wheel_impact = getattr(self, "wheel_impact", False)
            if wheel_impact:
                # impact_costs applies the all-body threshold once, after stacking.
                row.update(wheel_peak_n=legs.wheel_peak_n, body_peak_n=legs.body_peak_n)
                if self.wheel_risk:
                    row["wheel_assembly_peak_n"] = legs.wheel_assembly_peak_n
            row["reward"] = traversal_reward(
                legs.info, impact=not wheel_impact and getattr(self, "impact_penalty", False),
                motion_k=getattr(self, "motion_k", False))
            if "critic_state" in row:
                from .rl_critic import EQUAL, reward_parts
                net = self.model.training_value
                if net[-1].out_features == 3 or net.adv_weights != EQUAL:
                    row["critic_parts"] = reward_parts(legs.info)
            if self.gait_weight is not None:
                row["gait_sample"] = legs.info["gait_sample"]
        if self.model is not None and (self.rl_only or self.teacher is not None):
            # Training targets belong to the just-executed transition. Never
            # attach them to the student observation used to choose an action.
            if self.adaptive and legs.did_reset and self.ppo is None and 0. < beta < 1.:
                # Frozen snapshot of the last student's outcome. Used solely
                # for assigning control at the next reset of those lanes.
                successful = _gentle(legs.info, legs.info["goal"])
                self.failed_student = self.reset & ~self.takeover & ~successful & ~legs.info["numeric_reset"]
            if self.collect_leg_peaks:
                row["leg_toy_peak_n"] = legs.info["leg_toy_peak_n"].clone()
                if getattr(self, "v5_foot_rank", False):
                    row["foot_toy_peak_n"] = legs.info["foot_toy_peak_n"].clone()
            if "step_dx_m" in legs.info:
                row["step_dx_m"] = legs.info["step_dx_m"]
            if self.precision_distill:
                # ToyEpisodes snapshots the executed transition before autoreset.
                # Only replay's offline loss sees these three labels.
                for name in ("toy_events", "toy_contact_s", "episode_peak_toy_force_n"):
                    row[name] = legs.info[name]
            for name in ("sole_toy_peak_n", "sole_surface_peak_n", "sole_xy",
                         "measured_q", "measured_world_xy", "foot_contact", "landing_rotation", "landing_error_world",
                         "candidate_world", "terrain_target", "contact_target",
                         "teacher_risk", "foothold_delta", "foothold_valid"):
                if self.rl_only and name in ("teacher_risk", "foothold_delta", "foothold_valid",
                                              "candidate_world", "landing_error_world"):
                    continue
                if name in legs.info:
                    row[name] = legs.info[name]
        if self.model is not None:
            self.previous_q = legs.target
            if legs.did_reset:
                if self.navigation is not None:
                    self.navigation.reset(self.reset, legs.dynamics.intensity)
                self.previous_q = torch.where(self.reset[:, None], self.model.home, legs.target)
                if self.fast and legs.last_reset_ids is not None:
                    self.state.index_fill_(0, legs.last_reset_ids, 0.)
                else:
                    self.state.masked_fill_(self.reset[:, None], 0.)
        return row

    @torch.no_grad()
    def collect(self, steps, control_steps, beta, profile=False):
        if self.gait_weight is not None and (not self.rl_only or self.ppo_lanes is None
                                              or self.teacher is not None or not self.motion_k):
            raise ValueError("Gait guidance requires independent PPO with Trot measurements")
        if self.dagger_mse and beta:
            raise ValueError("Student-only sampling requires beta=0")
        if self.ppo is not None and beta and getattr(self, "ppo_lanes", None) is None:
            raise ValueError("No teacher takeovers during on-policy fine-tuning")
        if self.fade_distill and self.ppo_lanes is None:
            raise ValueError("Student landing labels require a joint Mix I rollout")
        self.clock = SampleClock(self.env.device) if profile else None
        # Replay needs the pre-rollout recurrent state even after in-place writes.
        initial = self.state.detach().clone() if self.fast else self.state.detach()
        rows = []
        frames = DepthFrames() if self.fast else None
        risk_writes = (DepthFrames() if (self.rl_only or self.teacher is not None)
                       and getattr(self.model, "replay_forecasts", False) else None)
        field_grids = (DepthFrames()
                       if getattr(self.model, "risk_field", None) is not None and (self.rl_only or self.teacher is not None)
                       else None)
        terminals = []
        summaries, demos, full = [], [], []
        physical = _physical_dr(self.env.legs)
        forks = None
        empty = getattr(self, "v5_direct", False) and not self.env.legs.task.toys
        if not empty and field_grids is not None and getattr(self.model.risk_field, "parallel_footholds", False):
            from .fork_supervision import Collector
            if getattr(self, "_forks", None) is None:
                self._forks = Collector(self.env, path=self.model.risk_field.path_footholds,
                                        foot_rank=getattr(self, "v5_foot_rank", False),
                                        v5_direct=getattr(self, "v5_direct", False))
            forks = self._forks
            if getattr(self, "v5_direct", False):
                forks.schedule(steps, control_steps, phase=self.env.legs.phase, sampled=self.ppo_lanes)
            else:
                forks.schedule(steps, control_steps)
        if self.adaptive:
            self.extra_demos = torch.zeros((), device=self.env.device, dtype=torch.long)
            physical["mix_g_extra_demo_episodes"] = self.extra_demos
        for tick in range(steps):
            # Lab resets finished lanes within step(). Snapshot *before* that
            # reset, or the student's outcome is credited to the next domain.
            if tick == 0 or self.env.legs.did_reset:
                is_full = self.env.legs.dynamics.intensity.eq(1.)
            rows.append(self._step(control_steps + tick, beta) if forks is None
                        else forks.step(self, rows, tick, control_steps, beta))
            if frames is not None:
                frames.append(rows[-1].pop("depth"), self.camera.fresh_device_ids, self.camera.fresh_ids)
            if risk_writes is not None:
                risk_writes.append_selected(rows[-1].pop("risk_write"), len(self.reset), self.camera.fresh_ids)
            if field_grids is not None:
                field_grids.append_selected(rows[-1].pop("field_grid"), len(self.reset), self.camera.fresh_ids)
            if tick == 0:
                dr = _vision_dr(self.camera, control_steps)
            # Separate student-only episodes even during the hand-off.
            info = self.env.legs.info
            if self.fast:
                if self.env.legs.did_reset:
                    # Snapshot the just-finished transitions before the counters
                    # are reused. Reduce all terminal ticks once per rollout.
                    terminals.append((self.reset, self.takeover, is_full,
                                      {key: info[key].clone() for key in _TERMINAL_FIELDS}))
                continue
            autonomous = self.reset & ~self.takeover
            summaries.append(episode_totals(info, autonomous))
            demos.append(episode_totals(info, self.reset & self.takeover))
            if self.env.legs.did_reset:
                done = autonomous & is_full
                goals = done & info["goal"]
                full.append(torch.stack((done, goals, _gentle(info, goals), done & info["timeout"])))
        batch = {k: torch.stack([r[k] for r in rows]) for k in rows[0]}
        if frames is not None:
            rows.clear()
            batch["depth_frames"] = frames.pack()
        if risk_writes is not None:
            batch["risk_write_frames"] = risk_writes.pack()
        if self.env.rejected:
            batch["valid"][:, sorted(self.env.rejected)] = False
        gait_metrics = {}
        if self.gait_weight is not None:
            from .rl_gait_reward import apply_guidance
            gait_metrics = apply_guidance(self.env.legs.task, batch, self.gait_weight)
            physical.update(gait_metrics)
        if self.clock:
            self.clock.end("pack")
        if field_grids is not None:
            from .risk_field import pack_field_labels
            batch["field_grid_frames"] = field_grids.pack()
            pose_src = batch["query_pose"] if "query_pose" in batch else batch.pop("field_pose")
            if "sole_toy_peak_n" in batch:
                from .sole_field import pack_sole_labels
                if empty:
                    # Keep the exact same predictor reads and replay inputs. No physical trials or
                    # negative-only training of the toy estimators during locomotion warmup.
                    batch["empty_course"] = torch.ones_like(batch["valid"])
                    del batch["foot_toy_peak_n"]
                else:
                    batch.update(pack_sole_labels(batch, pose_src, fine=self.model.risk_field.path_footholds))
                if forks is not None:
                    forks.finish(self.env, batch, pose_src, physical)
                    if getattr(self, "v5_foot_rank", False):
                        from .foot_rank import live_metrics
                        physical.update(live_metrics(batch))
                        del batch["foot_toy_peak_n"]
                    if self.clock:
                        self.clock.end("parallel_physics")
            else:
                batch["field_target_frames"], batch["field_valid_frames"] = pack_field_labels(
                    pose_src, batch["valid"], batch["fresh"], self.env.legs.task, len(batch["field_grid_frames"]),
                    wheel_risk=self.wheel_risk,
                )
            if self.clock:
                self.clock.end("field_labels")
        # Geometry labels consume query_pose. Keep the pre-action heading
        # only long enough to anchor the student's own issued point.
        observe_points = "point_lift" in batch and "measured_world_xy" in batch
        if self.fade_distill and not observe_points:
            raise RuntimeError("Missing student lock or measured foot positions in fading distillation")
        pose = batch["query_pose"] if observe_points else None
        label_rows = None
        if "query_pose" in batch:
            from .candidate_labels import label_rollout
            if self.clock:
                self.clock.end("other")
            label_rows = label_rollout(batch, self.env.legs.task, self.model.foot_memory.frequency,
                                       locked=self.locked_candidates and not self.rl_only,
                                       visibility_only=self.rl_only and self.sample_lock,
                                       support_only=self.spatial_actor or self.rl_only,
                                       wheel_risk=self.wheel_risk)
            if "plan_consistent" in batch and not self.spatial_actor:
                planned = batch["liftoff"] & batch["foothold_valid"]
                physical["plan_lock_count"] = planned.float().sum()
                physical["plan_conflict_count"] = (planned & ~batch["plan_consistent"]).float().sum()
            if self.clock:
                self.clock.end("candidate")
        if pose is not None:
            from . import student_landing
            self.student_landing_state, lifts = student_landing.anchor(batch, pose, self.student_landing_state)
            physical.update(lifts)
            del pose
        if "landing_error_world" in batch:
            from .distill_fk import landing_carry
            if self.landing_air is not None:
                batch["landing_initial_air"] = self.landing_air
            self.landing_air = landing_carry(batch, use_student=self.fade_distill)
            if observe_points:
                physical.update(student_landing.metrics(batch))
                if not self.fade_distill:
                    # Controls log identical metrics but retain the original
                    # teacher-relative PPO cost and replay objective.
                    student_landing.discard(batch)
        else:
            self.landing_air = None
        if self.clock:
            self.clock.end("landing")
        if "ppo_lane" in batch:
            from .mix_i import impact_costs
            eligible = batch["valid"] & batch["ppo_lane"] & ~batch["takeover"]
            denom = eligible.sum().clamp_min(1)
            for name, cost in impact_costs(batch, track_landing=not (self.spatial_actor or self.rl_only)).items():
                batch["reward"] -= cost
                physical["mix_i_cost_" + name] = torch.where(eligible, cost, 0.).sum() / denom
            if self.sample_lock:
                physical["mix_i_point_draws"] = (eligible[..., None] & batch["point_active"]).sum()
            physical["mix_i_ppo_fraction"] = batch["ppo_lane"].float().mean()
        if self.ppo is not None:
            from .distill_ppo import value
            legs = self.env.legs
            # policy_state caches the sample used at the next control tick.
            obs = self._sensors(legs, legs.policy_state(), preview=True)
            if "critic_state" in batch:
                from .rl_critic import encode, snapshot as capture_critic
                last = capture_critic(legs, legs.state())
                packed = torch.cat((batch.pop("critic_state"), last[None]))
                features = encode(packed, legs.task.hm)
                batch["privileged"], obs["privileged"] = features[:-1], features[-1]
            batch["bootstrap"] = value(self.model, **obs)
        if self.fast:
            totals, counts = _terminal_totals(terminals, self.reset, getattr(self, "ppo_lanes", None))
        else:
            totals = torch.stack((torch.stack(summaries).sum(0), torch.stack(demos).sum(0)))
            counts = torch.stack(full).sum((0, 2)) if full else totals.new_zeros(4)
        # Transfer all episode counters together. Never credit exploratory episodes
        # to the deterministic policy that will run on the robot.
        totals = totals.cpu()
        for name, values in zip(("greedy", "ppo"), totals[2:]):
            dr.update({f"mix_i_{name}_{key}": v for key, v in report(values).items()})
        stats = report(totals[0])
        stats["teacher_only"] = report(totals[1])
        # Same host read as the DR counters. Use pre-reset world X motion,
        # excluding invalid labels and lanes rejected anywhere in this rollout.
        speeds = {}
        if "step_dx_m" in batch:
            dx = batch.pop("step_dx_m")
            roles = dict(student=~batch["takeover"], teacher=batch["takeover"])
            if getattr(self, "v5_direct", False):
                roles.update(deterministic=~batch["ppo_lane"], sampled=batch["ppo_lane"])
            for name, controlled in roles.items():
                good = controlled & batch["valid"] & torch.isfinite(dx)
                speeds[name + "_forward_mps"] = (torch.where(good, dx, 0.).sum(), good.sum())
        if "depth_age_s" in batch:
            physical.update(_exposure_stats(batch["depth_age_s"], batch["fresh"], self.env.step_dt))
        snapshot = torch.stack((*physical.values(), batch["takeover"].float().mean(),
                                *(v for pair in speeds.values() for v in pair), *counts)).tolist()
        dr.update(zip(physical, snapshot))
        if gait_metrics:
            # Share the preceding device read without treating these as DR terms.
            stats.update((key, dr.pop(key)) for key in gait_metrics)
            stats["gait_leg_ticks"] = int(stats["gait_leg_ticks"])
        if observe_points:
            student_landing.normalize_metrics(dr)
        stats["teacher_fraction"] = snapshot[len(physical)]
        for i, name in enumerate(speeds):
            start = len(physical) + 1 + 2 * i
            distance, ticks = snapshot[start:start + 2]
            if ticks and math.isfinite(distance):
                dr[name] = distance / (ticks * self.env.step_dt)
        for name, value in zip(("episodes", "goals", "gentle_goals", "timeouts"), snapshot[-4:]):
            dr["dr_full_" + name] = int(value)
            dr["dr_weak_" + name] = stats[name] - int(value)
        if label_rows is not None:
            stats["candidate_geometry_rows"] = label_rows
        stats["domain"] = dr
        if self.clock:
            self.clock.end("other")
        if self.rl_only and not (self.sample_lock or self.spatial_actor):
            # Older continuous actors have no categorical lock likelihood.
            batch["explore_lane"] = batch.pop("ppo_lane")
        return initial, batch, stats

    @torch.no_grad()
    def evaluate(self, *, check_camera=None):
        """Score exactly the first traversal per lane, including all timeouts."""
        if self.model is not None and self.teacher is not None:
            raise RuntimeError("Cannot evaluate a student and teacher in the same stream")
        self.landing = None
        # The legacy landing observer constructs a privileged world-IK plan.
        # Direct V5 evaluation uses actual sole and leg outcomes only.
        if (self.teacher is not None or not getattr(self.model, "adaptive_distill", False)
                or hasattr(self.model, "_slow_trot_v1")):
            return self._evaluate(check_camera, None)
        from .distill_fk import LandingObserver

        legs = self.env.legs
        previous = legs.foot_observer
        observer = LandingObserver(legs)
        legs.foot_observer = observer
        try:
            totals = self._evaluate(check_camera, observer)
            self.landing = observer.report()
            return totals
        finally:
            legs.foot_observer = previous

    def _evaluate(self, check_camera, observer):
        from .vision_dr import V25_RAMP_STEPS

        pending = torch.ones_like(self.reset)
        results = []
        impact_peaks = {"rear": [], "wheel": [], "wheel_assembly": []}
        impact_valid = []
        foot_impacts = []
        motion = []
        self.measure_forecast = getattr(self.model, "future_risk", None) is not None
        self.measure_field = getattr(self.model, "risk_field", None) is not None
        if hasattr(self.model, "_slow_trot_v1") and not self.env.legs.task.toys:
            self.measure_forecast = self.measure_field = False
        self.forecast = None
        self.field_report = None
        field_obs = []
        sole = self.measure_field and getattr(self.model.risk_field, "sole", False)
        if sole:
            from .sole_field import SoleEvaluator
            landings = SoleEvaluator(pending)
        if self.measure_forecast:
            observations = []
            self.env.legs.collect_leg_peaks = True
        for tick in range(self.env.max_episode_length):
            row = self._step(V25_RAMP_STEPS + tick, None)
            info = self.env.legs.info
            if "step_dx_m" in info:
                valid = pending & ~info["numeric_reset"]
                motion.append((torch.where(valid, info["step_dx_m"], 0.), valid))
            # Rear leg peaks include the wheel, shank and upper limb. Keep
            # separate wheel measurements even when the policy has no forecast.
            rear = info.get("leg_toy_peak_n")
            if "foot_toy_peak_n" in info:
                foot_impacts.append(info["foot_toy_peak_n"])
            wheels = getattr(self.env.legs, "wheel_peak_n", None)
            if rear is not None or wheels is not None:
                impact_valid.append(pending & ~info["numeric_reset"])
            if rear is not None:
                impact_peaks["rear"].append(rear[:, 2:].amax(-1))
            if wheels is not None:
                impact_peaks["wheel"].append(wheels.amax(-1))
            if self.wheel_risk:
                impact_peaks["wheel_assembly"].append(self.env.legs.wheel_assembly_peak_n.amax(-1))
            if observer is not None:
                observer.record(info, pending)
            if self.measure_forecast:
                observations.append((row["issued_prob"], info["leg_toy_peak_n"], pending.clone(),
                                     self.reset.clone(), info["numeric_reset"]))
            if sole:
                # Read only for scoring after the command. No physics label
                # is ever supplied to the actor, its input cache or the ToF.
                landings.record(row, info, pending & ~info["numeric_reset"], self.reset)
            elif self.measure_field and row["fresh"].any():
                field_obs.append((
                    row["issued_field_prob"], row["issued_field_obs"], row["issued_field_pose"],
                    row["fresh"] & pending & ~info["numeric_reset"],
                ))
            if tick == 0 and check_camera is not None:
                check_camera(self.camera)
            results.append(episode_totals(self.env.legs.info, pending & self.reset))
            pending &= ~self.reset
            if tick % 20 == 19 and not pending.any():
                break
        if pending.any():
            raise RuntimeError("Missing terminal records at the traversal time limit")
        if self._student_commands is not None and self._student_commands.ticks != len(results):
            raise RuntimeError("Student action count does not match the evaluation ticks")
        self.first_speed = {}
        if motion and len(motion) == len(results):
            dx, ticks = (torch.stack(items).sum() for items in zip(*motion))
            self.first_speed = dict(first_dx_m=dx.item(), first_seconds=ticks.item() * self.env.step_dt)
        # Count each lane once. Omit a metric if even one tick lacks its signal.
        self.hard_contacts = {}
        if impact_valid and len(impact_valid) == len(results):
            valid = torch.stack(impact_valid)
            counts = {f"{name}_hard_episodes": ((torch.stack(values) > 60.) & valid).any(0).sum()
                      for name, values in impact_peaks.items() if len(values) == len(results)}
            if len(foot_impacts) == len(results):
                from .foot_rank import FEET
                foot = torch.stack(foot_impacts)
                for key, threshold in (("hit", .5), ("hard", 60.)):
                    per_foot = ((foot > threshold) & valid[..., None]).any(0).sum(0)
                    counts.update({f"foot_{f}_{key}_episodes": per_foot[i] for i, f in enumerate(FEET)})
            if counts:
                self.hard_contacts = dict(zip(counts, torch.stack(list(counts.values())).tolist()))
        if self.measure_forecast:
            from .future_risk import forecast_report
            prob, *actual = (torch.stack(items) for items in zip(*observations))
            if self.model.future_risk.windows is None:
                self.forecast = forecast_report(prob, *actual)
            else:
                from .risk_windows import MS, STEPS, warning_report
                self.window_reports = {
                    f"forecast_{ms}ms": forecast_report(prob[:, :, i], *actual, steps=tick)
                    for i, (ms, tick) in enumerate(zip(MS, STEPS))
                }
                self.forecast = self.window_reports.pop("forecast_120ms")
                self.window_reports["hard_warning"] = warning_report(prob, *actual)
                if self.spatial_actor:
                    from .lead_warning import first_hard, report
                    peaks, active, done, fault = actual
                    self.window_reports["lead80"] = report(first_hard(prob), peaks, active & ~fault, done)
                    from . import toy_anticipation
                    from .future_risk import future_labels
                    y, complete = future_labels(peaks, active & ~fault, done, steps=STEPS)
                    self.window_reports["toy_anticipation"] = toy_anticipation.report(
                        prob[:, :, 1:].float().diff(dim=2), y, complete, done)
        if sole:
            self.field_report = landings.report()
        elif self.measure_field and field_obs:
            from .risk_field import field_report
            f_probs, f_obs, f_poses, f_valid = (torch.stack(items) for items in zip(*field_obs))
            self.field_report = field_report(f_probs, f_obs, f_poses, f_valid, self.env.legs.task)
        return torch.stack(results).sum(0)
