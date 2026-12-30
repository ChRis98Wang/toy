"""Forget-Me-Not student for Toy, with direct joint positions at 50 Hz.

The 12 PPO outputs are normalized about a constant stance. A versioned
slow-clock experiment can apply a temporary, sensor-only actuator prior.
"""
from functools import lru_cache
import math

import numpy as np
import torch

from forget_me_not.algorithms.modules.memory_backbones.odometer import (
    MIRROR_STEP_SIGNS, lt_pose_move_torch,
)

from . import gait, waypoint
from .depth import FAR, NEAR
from .inference import T1Controller, _vector
from .policy import T1Policy
from .sync_read import HISTORY, SyncReader

FORMAT = "fmn_toy_joint_v1"
ADAPTIVE_VERSION = "adaptive_v1"
ADAPTIVE_V2 = "adaptive_v2"


@lru_cache(maxsize=8)
@torch.inference_mode(False)
def _normalization(device, dtype):
    return (torch.tensor(gait.HOME, device=device, dtype=dtype),
            torch.tensor(gait.SCALE, device=device, dtype=dtype))


def student_observation(ang_vel_local, gravity_projected, joint_q, joint_qd, previous_q_command, phase):
    """Build 44 sensor/clock features. Phase in cycles, previous target in radians.

    On reset, set previous_q_command to the home stance. At following
    ticks use the last issued command, including teacher takeovers during
    training. The simulated actuator delay happens downstream of this.
    """
    home, scale = _normalization(joint_q.device, joint_q.dtype)
    angle = phase * (2 * math.pi)
    return torch.cat((ang_vel_local, gravity_projected, joint_q - home, joint_qd,
                      (previous_q_command - home) / scale, angle.sin()[..., None],
                      angle.cos()[..., None]), dim=-1)


class JointStudent(T1Policy):
    """Keep the FMN act/packed-replay API. Decode its raw means to radians."""

    action_contract = FORMAT

    def __init__(self, profile="small", lo=None, hi=None, *, sync_read=False, plan_frequency=None,
                 foot_memory=False, future_risk=False, locked_plan=False, adaptive_distill=False):
        if type(sync_read) is not bool:
            raise ValueError("Expected boolean sync_read")
        if type(adaptive_distill) is not bool or (adaptive_distill and not (sync_read and foot_memory and future_risk)):
            raise ValueError("Adaptive distillation requires synchronized ToF memory and future risk")
        super().__init__(profile=profile, command_mode="waypoint", camera="tof_v25")
        self.adaptive_distill = adaptive_distill
        self.sync_read = sync_read
        if profile == "m":
            from .legacy_m import SoleReader
            if not adaptive_distill or plan_frequency is not None:
                raise ValueError("Profile M requires the H distillation contract")
            self.sync_reader = SoleReader(self.actor)
        elif sync_read:
            self.sync_reader = SyncReader(self.actor)
        self.critic.requires_grad_(False)
        self.log_std.requires_grad_(False)
        home, scale = _normalization(self.scale.device, self.scale.dtype)
        self.register_buffer("home", home.clone(), persistent=False)
        self.register_buffer("joint_scale", scale.clone(), persistent=False)
        # Keep constants on the actor's device instead of constructing three
        # CPU tensors and copying them to CUDA on every odometer tick.
        self.register_buffer("_step_bound", home.new_tensor(self.actor.odometer_step_bounds[:3]), persistent=False)
        self.register_buffer("_step_sign", home.new_tensor(MIRROR_STEP_SIGNS[:3]), persistent=False)
        if (lo is None) != (hi is None):
            raise ValueError("Supply both lower and upper actuator limits")
        if lo is None:
            lo, hi = gait.LIMITS.T
        for name, limits in (("lo", lo), ("hi", hi)):
            bound = torch.as_tensor(limits, device=home.device, dtype=home.dtype)
            if bound.shape not in ((12,), (4, 3)):
                raise ValueError("Expected 12 leg limits in FL, FR, RL, RR order")
            self.register_buffer(name, bound.detach().reshape(12).clone())
        self.validate_limits()
        if type(foot_memory) is not bool or (foot_memory and not sync_read):
            raise ValueError("Explicit ToF memory requires synced observations")
        if foot_memory:
            from .foot_memory import FootMemory
            with torch.random.fork_rng(devices=[]):
                self.foot_memory = FootMemory().to(self.home)
        if type(future_risk) is not bool or (future_risk and not foot_memory):
            raise ValueError("Future impact prediction requires explicit synchronized ToF memory")
        if future_risk:
            from .future_risk import FutureRisk
            with torch.random.fork_rng(devices=[]):
                if profile == "m":
                    from .legacy_m import SoleRisk
                    self.future_risk = SoleRisk(self.actor.memory_dim).to(self.home)
                    self.foot_memory.state_size += 8  # conditional 40 ms probabilities
                else:
                    self.future_risk = FutureRisk(self.actor.memory_dim).to(self.home)
            # Prepend probabilities to D's negative-indexed read/bank tail.
            # K-Memory and K-Concat read the preceding forecast here on
            # fresh frames. Other variants use this tail only for telemetry.
            self.foot_memory.state_size += 8
        if locked_plan and plan_frequency is None:
            raise ValueError("Locked plans require a Trot clock")
        if plan_frequency is not None:
            self.enable_plan_action(plan_frequency, locked=locked_plan)

    def enable_candidates(self, frequency, *, locked=False, use_risk=True, conditioned=False):
        """Use the same per-leg layout in deployments and packed training."""
        from .candidate_risk import CandidateRisk
        if conditioned and not (locked and use_risk):
            raise ValueError("Conditioned actions require a risk-scored swing lock")
        if not self.adaptive_distill or self.candidates is not None:
            raise ValueError("Candidate selection requires an unextended adaptive student")
        with torch.random.fork_rng(devices=[]):
            self.candidates = CandidateRisk(self.actor.memory_dim, frequency, conditioned=conditioned).to(self.home)
        if conditioned:
            self.action_profile = "conditioned"
        if locked:
            self.candidates.set_lock(use_risk=use_risk)
            self.foot_memory.stationary_bootstrap = True
        self.foot_memory.local_read = True
        self.foot_memory.frequency = frequency

    def enable_risk_windows(self):
        self.future_risk.widen()
        # Replace 8 telemetry values with 4 x 8. The bank remains at the tail.
        self.foot_memory.state_size += 24

    def enable_risk_field(self, control_mode="observe", *, detach_memory=False):
        """Attach the local 2D continuous toy risk probability field head."""
        from .risk_field import FEATURE_DIM, RiskFieldHead
        if self.foot_memory is None or self.future_risk is None:
            raise ValueError("Risk field requires explicit ToF memory and future risk")
        if self.risk_field is not None:
            raise ValueError("Risk field already enabled")
        with torch.random.fork_rng(devices=[]):
            self.risk_field = RiskFieldHead(
                self.actor.memory_dim, control_mode=control_mode, detach_memory=detach_memory
            ).to(self.home)
        if control_mode == "future":
            self.future_risk.attach_field(FEATURE_DIM)

    def enable_sweep(self, *, restore=False):
        from .swept_risk import SweptRisk
        if (self.risk_field is None or self.risk_field.control_mode != "future"
                or not getattr(self.candidates, "state_size", 0)):
            raise ValueError("Swept ranking needs a future field and locked candidates")
        if self.risk_field.sweep is None:
            self.risk_field.sweep = SweptRisk(restore=restore).to(self.home)

    def risk_field_map(self, state):
        """Return contact probability and observed mask. V2 uses the last delivered 64×48 raster."""
        if self.risk_field is None:
            raise ValueError("No 2D risk field head in this checkpoint")
        if self.risk_field.path_footholds:
            # Evaluate the fine prediction actually issued at frame delivery.
            from .landing_bank import FINE_H, FINE_W
            slot = self._map_history(state)[:, -1]
            encoded = slot[:, :-4].reshape(-1, FINE_H, FINE_W)
            known = (encoded >= 1.) & (encoded <= 2.)
            return torch.where(known, 2. - encoded, .5), known
        prob, grid = self.risk_field.split_state(self._risk_field_state(state))
        return prob, (grid[:, 3] > 0.5)

    @torch.no_grad()
    def foothold_safety_map(self, state):
        """Read a sole-labelled field only. Geometry priors are not probabilities of landing safely."""
        if not getattr(self.risk_field, "sole", False):
            return None
        prob, seen = self.risk_field_map(state)
        observed = seen & torch.isfinite(prob) & (prob >= 0.) & (prob <= 1.)
        return torch.where(observed, 1. - prob.float(), torch.nan), observed

    def risk_field_grid(self, state):
        """Return [N, 4, 32, 24] evidence grid from recurrent state."""
        if self.risk_field is None:
            raise ValueError("No 2D risk field head in this checkpoint")
        _, grid = self.risk_field.split_state(self._risk_field_state(state))
        return grid

    def window_probabilities(self, state):
        """[lane, 40/80/120/200 ms, leg, contact/hard]."""
        if self.future_risk is None or self.future_risk.windows is None:
            raise ValueError("No multi-horizon predictor")
        return state[:, -self.foot_memory.state_size:][:, :32].reshape(len(state), 4, 4, 2)

    def risk_probabilities(self, state):
        """View [lanes, FL/FR/RL/RR, contact/hard] immediately after act()."""
        if self.future_risk is None:
            raise ValueError("No future risk head in this checkpoint")
        if self.future_risk.windows is not None:
            return self.window_probabilities(state)[:, 2]
        return state[:, -self.foot_memory.state_size:][:, :8].reshape(len(state), 4, 2)

    def sole_near_probabilities(self, state):
        """Memory M's 40 ms contact/hard forecast, following the 120 ms pair."""
        if self.profile != "m":
            raise ValueError("40 ms risk requires profile M")
        return state[:, -self.foot_memory.state_size:][:, 8:16].reshape(len(state), 4, 2)

    def foothold_points(self, state):
        """Read-only viewer interface. Coordinates are relative to the current heading."""
        if self.foot_memory is None:
            raise ValueError("This model has no explicit foothold bank")
        return self.foot_memory.points(state)

    def enable_plan_action(self, frequency, *, locked=False):
        from .distill_plan_head import PlanAction
        from .locked_plan import LockedPlanAction
        if locked and not self.sync_read:
            raise ValueError("Locked plans require synchronized Trot")
        if self.foot_memory is not None and not self.adaptive_distill:
            raise ValueError("Cannot add a plan head to a spatial-memory student")
        if self.plan_action is not None:
            raise ValueError("Student already uses the plan action head")
        # Keep the subsequent rollout RNG identical to the ordinary Trot student.
        with torch.random.fork_rng(devices=[]):
            plan_type = LockedPlanAction if locked else PlanAction
            self.plan_action = plan_type(self.actor.memory_dim, frequency).to(self.home)

    @classmethod
    def from_payload(cls, ck):
        """Use the same strict architecture selection in play, robot and training."""
        if ck.get("format") != FORMAT:
            raise ValueError(f"Expected a distilled {FORMAT} checkpoint")
        from . import rl_clock
        clock_mode = rl_clock.validate(ck)
        cfg = ck.get("config", {})
        variant = cfg.get("mixed_variant")
        adaptive = cfg.get("adaptive_distill") is not None
        plan = cfg.get("plan_action", False)
        from .distill_protocol import CONDITIONED, MARKER, SINGLE_LOCK, SPATIAL_ACTOR, restore_actions
        spatial = cfg.get("action_profile") == SPATIAL_ACTOR
        if spatial != (variant == "K") or (not spatial and any(
                key in cfg for key in ("k_inputs", "motion_k", "risk_grad_mode"))):
            raise ValueError("Mix K requires the spatial actor")
        if spatial:
            from .distill_fade import validate
            validate(cfg)
        conditioned = cfg.get("action_profile") in CONDITIONED
        if (variant == "H" and not conditioned) or (conditioned and (
                variant not in ("H", "E", "F") or cfg.get("adaptive_distill") != ADAPTIVE_V2)):
            raise ValueError("Unknown conditioned student contract")
        if adaptive and (cfg["adaptive_distill"] not in (ADAPTIVE_VERSION, ADAPTIVE_V2)
                         or variant not in ("A", "B", "C", "D", "E", "F", "H", "K")
                         or not cfg.get("sync_read") or cfg.get("dagger_mse", False) is not False
                         or plan != (variant in ("B", "E"))):
            raise ValueError("Unknown or inconsistent adaptive distillation contract")
        if type(plan) is not bool or (plan and cfg.get("gait") != "trot-precision"):
            raise ValueError("Plan-conditioned actions require a precision Trot student")
        from .locked_plan import VERSION as LOCK_VERSION
        locked = variant == "E"
        if (cfg.get("plan_lock") != (LOCK_VERSION if locked else None)
                or (locked and (not plan or cfg.get("dagger_mse") or not cfg.get("sync_read")))):
            raise ValueError("Unknown or inconsistent locked plan contract")
        from .foot_memory import VERSION
        from .future_risk import VERSION as RISK_VERSION
        if ck["profile"] == "m":
            from .legacy_m import READER, RISK_VERSION, NEAR
            if (variant != "H" or not conditioned or cfg.get("profile") != "m"
                    or cfg.get("sole_reader") != READER or cfg.get("near_risk_steps") != NEAR
                    or cfg.get("future_risk_steps") != 6 or "risk_windows" in cfg or "risk_field" in cfg):
                raise ValueError("Inconsistent M sole query or risk contract")
        future = adaptive or variant == "F"
        if cfg.get("future_risk") != (RISK_VERSION if future else None):
            raise ValueError("Unknown or inconsistent future risk contract")
        explicit = adaptive or variant in ("D", "F")
        if (cfg.get("foot_memory") != (VERSION if explicit else None)
                or (explicit and (cfg.get("gait") != ("trot" if clock_mode else "trot-precision")
                                  or not (adaptive or cfg.get("dagger_mse"))))):
            raise ValueError("Unknown or inconsistent ToF memory contract")
        model = cls(ck["profile"], sync_read=cfg.get("sync_read", False), foot_memory=explicit, future_risk=future,
                    plan_frequency=ck["frequency"] if plan else None, locked_plan=locked, adaptive_distill=adaptive)
        from .candidate_risk import LOCK_VERSION as CANDIDATE_LOCK
        contract = cfg.get("candidate_lock")
        if contract is not None and (contract != CANDIDATE_LOCK or cfg.get("adaptive_distill") != ADAPTIVE_V2):
            raise ValueError("Unknown or inconsistent candidate swing lock")
        if cfg.get("adaptive_distill") == ADAPTIVE_V2 and not spatial:
            model.enable_candidates(ck["frequency"], locked=contract is not None,
                                    use_risk=cfg.get("candidate_use_risk", True), conditioned=conditioned)
        if "risk_windows" in cfg:
            from .risk_windows import VERSION as WINDOWS_VERSION
            if (cfg["risk_windows"] != WINDOWS_VERSION or variant not in ("E", "F", "K")
                    or cfg.get("action_profile") not in (*CONDITIONED, "full", SPATIAL_ACTOR)
                    or cfg.get("adaptive_distill") != ADAPTIVE_V2):
                raise ValueError("Unknown risk windows contract")
            model.enable_risk_windows()
        if "risk_field" in cfg:
            from .risk_field import MAP_VERSIONS, MODES as FIELD_MODES
            mode = cfg.get("risk_field_mode", "observe")
            map_mode = cfg.get("risk_map_mode", "legacy")
            if (map_mode not in MAP_VERSIONS or cfg["risk_field"] != MAP_VERSIONS[map_mode]
                    or mode not in FIELD_MODES):
                raise ValueError("Unknown risk field contract")
            model.enable_risk_field(
                control_mode=mode,
                detach_memory=bool(cfg.get("risk_field_detach_memory", False)),
            )
            model.risk_field.map_mode = map_mode
            from .action_risk import MULTI
            model.risk_field.sole = cfg.get("action_risk") == MULTI or "parallel_footholds" in cfg
            if "parallel_footholds" in cfg:
                model.risk_field.enable_parallel_footholds(cfg["parallel_footholds"], restore=True)
                model.risk_field.v5_foot_rank = "v5_foot_rank" in cfg
        elif "risk_map_mode" in cfg:
            raise ValueError("Risk map mode requires a risk field")
        if spatial:
            from . import spatial_actor
            spatial_actor.install(model, ck["frequency"], inputs=cfg.get("k_inputs", "full"),
                                  motion_k="motion_k" in cfg)
            if "v4_bias" in cfg:
                model.spatial_actor.landing_reader.enable_bias(cfg["v4_bias"], ck["frequency"])
            if "motion_k" in cfg:
                model.spatial_actor.motion.risk_grad_mode = cfg.get("risk_grad_mode", "shared")
        elif "field_rank" in cfg:
            if cfg["field_rank"] == "swept_v1":
                model.enable_sweep(restore=True)
            elif cfg["field_rank"] == "off":
                from .mix_i import VERSION as MIX_I_VERSION
                if (cfg.get("mix_i") != MIX_I_VERSION or cfg.get("risk_map_mode") != "anchored"
                        or cfg.get("risk_field_mode") != "future" or not contract
                        or not cfg.get("candidate_use_risk") or not cfg.get("risk_windows")):
                    raise ValueError("Disabled field ranking requires an anchored Mix I future field")
            else:
                raise ValueError("Unknown field ranking version")
        if not spatial:
            restore_actions(model, cfg)
        if spatial or cfg.get("action_profile") == SINGLE_LOCK:
            keys = [spatial_actor.MARKER if spatial else MARKER]
            if spatial:
                for mode, key in spatial_actor.HISTORY_MARKERS.items():
                    if (key in ck["student"]) != (mode == model.spatial_actor.inputs):
                        raise ValueError(f"Invalid spatial actor checkpoint marker for K-{mode.title()}")
                    if key in ck["student"]:
                        keys.append(key)
            for key in keys:
                marker = ck["student"].get(key)
                if (not torch.is_tensor(marker) or marker.ndim or marker.dtype != torch.uint8
                        or marker.item() != 1):
                    label = "spatial actor" if spatial else "single-lock"
                    raise ValueError(f"Invalid {label} checkpoint marker")
        if clock_mode:
            rl_clock.install(model, clock_mode, ck)
            for key in ("lo", "hi", "scale"):
                if not torch.equal(getattr(model, key), ck["student"][key]):
                    raise ValueError("Invalid T1 limits or sensor normalization")
        model.load_state_dict(ck["student"], strict=True)
        if "v4_bias" in cfg:
            beta = model.spatial_actor.landing_reader.v4_beta.item()
            if not 0. <= beta <= 2. or (cfg["v4_bias"] == "off" and beta != 0.):
                raise ValueError("Invalid V4 attention bias strength")
            if clock_mode and beta:
                from .trajectory_guard import validate_active
                validate_active(beta, ck.get("risk_gate", {}))
                if not ck["gait_course"]["last_stage"]:
                    raise ValueError("Empty course cannot enable risk guidance")
        if plan and "auxiliary" in ck:
            for name, tensor in model.plan_action.predictor.state_dict().items():
                other = ck["auxiliary"].get("foothold." + name)
                if other is None or not torch.equal(tensor, other):
                    raise ValueError("Student and auxiliary foothold weights disagree")
        model.validate_limits()
        return model

    def validate_limits(self):
        ok = (torch.isfinite(self.lo) & torch.isfinite(self.hi) &
              (self.lo < self.hi) & (self.lo <= self.home) & (self.home <= self.hi))
        if not ok.all():
            raise ValueError("Expected finite leg command limits containing the home pose")

    ik_fade = None

    @property
    def ik_alpha(self):
        return self.ik_fade.alpha if self.ik_fade is not None else 0.

    def decode(self, mean, *, clamp=True, proprio=None, command=None):
        """Translate the exact latent PPO draw (or its deterministic mean).

        The fixed actuator map is outside the Gaussian. Blend two feasible
        targets, so a fade step is bounded even for arbitrarily large draws.
        The unassisted branch never reads the optional inputs or imports IK.
        """
        angles = self.home + self.joint_scale * mean
        direct = angles.clamp(self.lo, self.hi) if clamp else angles
        alpha = self.ik_alpha
        if alpha == 0.:
            return direct
        if not 0. < alpha <= 1. or proprio is None or command is None:
            raise ValueError("Assisted control requires a valid alpha, proprioception and waypoint")
        from .nominal_gait import RESIDUAL_SCALE, nominal_action
        nominal = nominal_action(proprio, command, self.home, self.joint_scale, self.lo, self.hi)
        assisted = self.home + self.joint_scale * (nominal + RESIDUAL_SCALE * mean.tanh())
        if clamp:
            assisted = assisted.clamp(self.lo, self.hi)
        return torch.lerp(direct, assisted, alpha)

    def _sample_odometer(self, encoded, odo):
        """Evaluate both reflected views in a single GRU gate, as in packed replay."""
        a = self.actor
        width = a.odometer_hidden_dim
        h, mirrored, total, started = odo.split((width, width, 3, 1), -1)
        both = a._side_odometer_gate(encoded, torch.cat((h, mirrored), 0))
        raw = a.odometer_increment_scale * a.odo_head(both)[:, :3]
        normal, reflected = (self._step_bound * (raw / self._step_bound).tanh()).chunk(2)
        step = .5 * started * (normal + self._step_sign * reflected)
        # The reference is stationary. Keep its integrated pose in the state
        # even though the policy head consumes masked odometry.
        total = lt_pose_move_torch(total, torch.cat((step, torch.zeros_like(step)), -1))
        return step, torch.cat((*both.chunk(2), total, torch.ones_like(started)), -1)[None]

    @torch.no_grad()
    def sample_inplace(self, obs, state, fresh_ids, *, selection=None):
        """Consume one tick on private rollout storage. Snapshot once before collecting.

        Each choice owns its storage for subsequent imitation or PPO replay.
        The public act() used on the robot and during replay remains functional.
        """
        a = self.actor
        if not (a.odometer_mirror and a.odometer_integrate == "lt_pose"
                and a.odometer_reference_step == "none" and a.odometer_head_mask
                and a.odometer_policy_input and a.odometer_gyro is None):
            raise ValueError("In-place collection requires the standard T1 odometer")
        mean, updated, aux = self._actor_tick(
            obs["proprio"], obs["command"], obs["depth"], obs["fresh"], state,
            fresh_ids=fresh_ids, depth_age_s=obs.get("depth_age_s"),
            rollout_odometer=self._sample_odometer, selection=selection,
        )
        return mean, updated, aux["choice"]


class JointController(T1Controller):
    """Single-robot inference, reusing only the FMN camera and timing interface."""

    action_contract = FORMAT

    def __init__(self, policy, *, frequency, device="cpu", max_age_s=.15, timeout_s=.50, initial_phase=0.):
        if getattr(policy, "sync_read", False) and max_age_s > (HISTORY + 1) * gait.DT:
            raise ValueError("Fresh frame age exceeds available odometry history")
        if hasattr(policy, "_slow_trot_v1") and frequency != policy.foot_memory.frequency:
            raise ValueError("Deployment and policy clocks disagree")
        self.initial_phase = initial_phase
        super().__init__(policy, device=device, frequency=frequency, enhanced_tof=True,
                         max_age_s=max_age_s, timeout_s=timeout_s)
        self.policy.validate_limits()

    @classmethod
    def from_checkpoint(cls, path, *, device="cpu", **timing):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        config = ckpt.get("config", {})
        policy = JointStudent.from_payload(ckpt)
        if policy.spatial_actor is not None and policy.spatial_actor.inputs == "pure":
            # Validate the complete training state first. The deployed path
            # needs only the camera, proprioception, waypoint and FMN memory.
            policy.foot_memory = policy.future_risk = policy.risk_field = None
        if config.get("gait") == "cat-smooth" and config.get("teacher_speed", .2) > .5:
            timing.setdefault("initial_phase", .25)
        return cls(policy, frequency=ckpt["frequency"], device=device, **timing)

    @torch.inference_mode()
    def reset(self, phase=None):
        """Clear all history at the stored gait's support phase or an explicit alternate."""
        if phase is None:
            phase = self.initial_phase
        if not 0. <= phase < 1.:
            raise ValueError("Expected initial phase in [0,1)")
        self.phase = self.policy.home.new_full((1,), phase)
        self.memory = self.policy.initial(1)
        self.previous_q_command = self.policy.home[None]
        self.time_s = self.depth_time_s = self._depth = None

    def _frame(self, now, frame, stamp):
        # Let the standard timing and V25 shape checks run first. A raw
        # exposure with only isolated returns can be empty after reduction.
        z, stamp, fresh = super()._frame(now, frame, stamp)
        if self.policy.sync_read and fresh and not ((z >= NEAR) & (z < FAR)).any():
            raise ValueError("No usable ToF optical Z in metres after preprocessing")
        return z, stamp, fresh

    @torch.inference_mode()
    def window_probabilities(self):
        """Sensor-only 40/80/120/200 ms forecasts, or None for older policies."""
        head = self.policy.future_risk
        if self.time_s is None or head is None or head.windows is None:
            return None
        return self.policy.window_probabilities(self.memory)[0].cpu().numpy().copy()

    @torch.inference_mode()
    def risk_probabilities(self):
        """Latest 4x2 forecast after step(), or None before a tick or for other variants."""
        if self.time_s is None or self.policy.future_risk is None:
            return None
        return self.policy.risk_probabilities(self.memory)[0].cpu().numpy().copy()

    @torch.inference_mode()
    def near_probabilities(self):
        """40 ms per-leg probability pair after step(), for M only."""
        if self.time_s is None or self.policy.profile != "m":
            return None
        return self.policy.sole_near_probabilities(self.memory)[0].cpu().numpy().copy()

    @torch.inference_mode()
    def risk_field(self):
        """Return probability and mask after step(). V2 uses the last delivered 64×48 frame."""
        if self.time_s is None or self.policy.risk_field is None:
            return None
        prob, obs = self.policy.risk_field_map(self.memory)
        return prob[0].cpu().numpy().copy(), obs[0].cpu().numpy().copy()

    @torch.inference_mode()
    def foothold_safety(self):
        """After step(), return independent (safety, observed) NumPy arrays or None.

        For sole-labelled checkpoints only. Each entry estimates the
        probability of avoiding toy contact (>0.5 N) at sole/tire touchdown,
        conditional on landing there. Unknown entries are NaN and False.
        Rows increase forward from -0.36 m, columns left from -0.48 m,
        cell width 0.04 m for [32,24] or 0.02 m for V2 [64,48]. V2 uses
        the heading at last delivery. No reachability or clearance guarantee.
        """
        if self.time_s is None:
            return None
        result = self.policy.foothold_safety_map(self.memory)
        if result is None:
            return None
        return tuple(v[0].cpu().numpy().copy() for v in result)

    @torch.inference_mode()
    def step(self, *, time_s, omega, gravity, q, qd, command, depth_m=None, depth_time_s=None):
        """Return a NumPy vector of 12 absolute angles (radians) in gait.MOTORS order.

        Supply body gyro, unit projected gravity, leg q/qd and heading-frame
        [x_h, y_h, sin(yaw_error), cos(yaw_error), remaining_seconds]. Use a
        common monotonic clock for ticks and new optical-Z depth exposures
        (190×288 V25 raw or 42×72 processed, metres). Synchronized students
        reject fresh frames with no valid return on the policy grid. No actuator I/O.
        """
        if not math.isfinite(time_s) or (
            self.time_s is not None and abs(time_s - self.time_s - gait.DT) > gait.DT / 2
        ):
            raise ValueError("Expected consecutive 50 Hz ticks. Reset after a discontinuity")
        gravity = _vector(gravity, 3, "gravity")
        if abs(np.linalg.norm(gravity) - 1.) > .05:
            raise ValueError("Expected unit projected gravity")
        command = _vector(command, 5, "waypoint command")
        if (math.hypot(*command[:2]) > waypoint.MAX_DISTANCE + 1.e-6 or
                abs(math.hypot(*command[2:4]) - 1.) > 1.e-4 or
                not 0. <= command[4] <= np.finfo(np.float32).max):
            raise ValueError("Expected a waypoint within 5 m, a unit heading pair and nonnegative time")
        values = np.concatenate((_vector(omega, 3, "omega"), gravity, _vector(q, 12, "q"),
                                 _vector(qd, 12, "qd"), command))
        if np.abs(values).max() > np.finfo(np.float32).max:
            raise ValueError("Sensor values must be representable in float32")
        inputs = torch.as_tensor(values[None], dtype=torch.float32, device=self.device)
        gyro, g, pos, vel, cmd = inputs.split((3, 3, 12, 12, 5), dim=-1)
        x = student_observation(gyro, g, pos, vel, self.previous_q_command, self.phase)
        depth, stamp, fresh = self._frame(time_s, depth_m, depth_time_s)
        timing = {"depth_age_s": x.new_tensor([time_s - stamp])} if self.policy.sync_read else {}
        mean, memory, _ = self.policy.act(x, cmd, depth, torch.tensor([fresh], device=self.device), self.memory, **timing)
        if not torch.isfinite(mean).all():
            raise FloatingPointError("Non-finite student command before joint limits")
        angles = self.policy.decode(mean, proprio=x, command=cmd)
        result = angles[0].cpu().numpy().copy()
        if not np.isfinite(result).all():
            raise FloatingPointError("Non-finite student command")
        self.phase = (self.phase + gait.DT * self.frequency) % 1.
        self.previous_q_command, self.memory = angles, memory
        self._depth, self.depth_time_s, self.time_s = depth, stamp, time_s
        return result
