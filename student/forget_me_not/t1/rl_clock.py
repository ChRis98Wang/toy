"""Fixed V5-Direct student clock and an optional, finite-life actuator prior.

No training geometry, teacher or solver import on the unassisted path.
"""
from dataclasses import dataclass

import torch

from .gait import DT
from .v5_course import VERSION as COURSE_VERSION

SLOW = dict(gait="trot", frequency=1.65, speed=.30, duty=.60, lift=.073)
HZ = SLOW["frequency"]
STRIDE = 2. * SLOW["speed"] * SLOW["duty"] / HZ
RESIDUAL_SCALE = .25
QUIET_GAINS = (.25, .08, .07)
RECOVERY_GAINS = (.55, .18, .14)
LEAN_BAND = (.085, .205)
MARKER = "_slow_trot_v1"
# One unit per completed PPO update. Even a stalled policy must spend the
# last 5k updates of the 50k protocol entirely on its own. No reactivation.
RAMP = 5000
LATEST_START = 40000
MODES = ("slow", "slow-ik")
FORK_TICKS = 10


def contract(mode):
    if mode not in MODES:
        raise ValueError("Unknown low-speed gait mode")
    clock = dict(version=1, mode=mode, **SLOW, stride_m=STRIDE, step_s=DT, proprio=44, command=5,
                 action=12, risk_ticks=[2, 4, 6, 10], fork_ticks=FORK_TICKS)
    if mode == "slow-ik":
        clock["ik"] = dict(version=2, gate=COURSE_VERSION, stable_windows=2,
                           fade_updates=RAMP, latest_start=LATEST_START,
                           zero_after=LATEST_START + RAMP, residual="tanh", residual_scale=RESIDUAL_SCALE,
                           controller="imu_trot_gate_v2", ppo="latent_normal", lean_band=list(LEAN_BAND),
                           quiet_gains=list(QUIET_GAINS), recovery_gains=list(RECOVERY_GAINS))
    return clock


def path_phase(upcoming):
    """Rising swing with commanded touchdown still in the ten-action tape."""
    last = upcoming + (FORK_TICKS - 1) * DT * HZ
    return (upcoming <= .20) & (last >= .40 + 1.e-6)


@dataclass
class Fade:
    iteration: int = 0
    removed: int = 0
    zero_after: int = 0

    @property
    def alpha(self):
        return (RAMP - self.removed) / RAMP

    @property
    def pure_updates(self):
        return self.iteration - self.zero_after if self.zero_after else 0

    def dump(self):
        return dict(iteration=self.iteration, removed=self.removed, zero_after=self.zero_after,
                    alpha=self.alpha, pure_updates=self.pure_updates)

    def advance(self, iteration, stable):
        """Use the last completed gate, never partial results from this rollout."""
        if iteration != self.iteration + 1:
            raise ValueError("Nonsequential IK update")
        self.iteration = iteration
        before = self.alpha
        reason = "pure" if not before else "hold"
        if before and (stable or iteration > LATEST_START):
            self.removed += 1
            reason = "stable" if stable else "deadline"
            if self.removed == RAMP:
                self.zero_after = iteration
        return dict(ik_alpha=before, ik_next_alpha=self.alpha, ik_decision=reason,
                    ik_pure_updates=self.pure_updates, ik_zero_after=self.zero_after)

    @classmethod
    def restore(cls, ck):
        data = ck.get("ik_fade")
        if not isinstance(data, dict) or any(type(data.get(k)) is not int for k in
                                             ("iteration", "removed", "zero_after", "pure_updates")):
            raise ValueError("Missing IK schedule state")
        state = cls(data["iteration"], data["removed"], data["zero_after"])
        i, n, z = state.iteration, state.removed, state.zero_after
        if (type(data.get("alpha")) is not float or data != state.dump() or i != ck["iteration"]
                or not 0 <= n <= min(RAMP, max(i - 200, 0))
                or n < min(RAMP, max(0, i - LATEST_START))
                or (n < RAMP and z != 0)
                or (n == RAMP and not RAMP + 200 <= z <= min(i, LATEST_START + RAMP))):
            raise ValueError("Inconsistent IK schedule state")
        return state


def install(model, mode, ck=None):
    """An explicit state-dict key prevents silent interchange with 3.2 Hz."""
    if (mode not in MODES or model.foot_memory.frequency != HZ or not model.risk_field.trajectory_footholds
            or not model.risk_field.v5_foot_rank or model.spatial_actor.landing_reader.frequency != HZ):
        raise ValueError("Fixed slow gait requires V5 and a matching clock")
    model.ik_fade = (Fade.restore(ck) if ck else Fade()) if mode == "slow-ik" else None
    marker = torch.tensor([round(HZ * 100), round(SLOW["duty"] * 100),
                           round(SLOW["speed"] * 100), round(SLOW["lift"] * 1000), MODES.index(mode)], dtype=torch.int32)
    if ck is not None:
        saved = ck["student"].get(MARKER)
        if not torch.is_tensor(saved) or saved.dtype != marker.dtype or not torch.equal(marker, saved.cpu()):
            raise ValueError("Wrong slow gait checkpoint marker")
    model.register_buffer(MARKER, marker.to(model.home.device))


def validate(ck):
    """Common to native play, robot, plan and resume, including raw payloads."""
    import hashlib
    from .gait import MJCF
    from .landing_bank import TRAJECTORY_VERSION
    from .foot_rank import VERSION as FOOT_RANK
    from .risk_windows import VERSION, STEPS
    from .future_risk import HORIZON
    cfg = ck["config"]
    spec = cfg.get("rl_finetune", {})
    if "student_clock" not in cfg:
        if (cfg.get("v5_direct") or "student_clock" in spec or "ik_fade" in ck or cfg.get("gait") == "trot"
                or MARKER in ck["student"] or (cfg.get("mixed_variant") == "K" and ck["frequency"] == HZ)):
            raise ValueError("Missing slow gait contract")
        return None
    clock = cfg["student_clock"]
    mode = clock.get("mode") if isinstance(clock, dict) else None
    if (clock != contract(mode) or ck["frequency"] != HZ or cfg.get("teacher_speed") != SLOW["speed"]
            or cfg.get("gait") != SLOW["gait"] or cfg.get("adaptive_speed") is not False
            or cfg.get("mixed_variant") != "K" or cfg.get("parallel_footholds") != TRAJECTORY_VERSION
            or cfg.get("v5_direct") is not True or cfg.get("v5_foot_rank") != FOOT_RANK
            or cfg.get("v4_bias") != "normal" or cfg.get("front_square") is not True
            or not spec.get("front_square") or spec.get("trajectory_mode") != "learn"
            or cfg.get("risk_windows") != VERSION or list(STEPS) != clock["risk_ticks"]
            or cfg.get("future_risk_steps") != HORIZON or HORIZON != 6
            or cfg.get("risk_grad_mode") != "isolated" or cfg.get("k_inputs") != "full"
            or cfg.get("risk_field_detach_memory") is not True or cfg.get("dr_profile") != "deploy"
            or cfg.get("vision_dr") != "v25" or cfg.get("progressive_timeout") is not False
            or spec.get("v5_direct") is not True or spec.get("experiment") != "V5-Direct"
            or cfg.get("sync_read") is not True or ck["profile"] != "compact"
            or cfg.get("profile") != "compact" or cfg.get("start_mode") != "mixed"
            or cfg.get("toy_shapes") != "rich" or cfg.get("k_scratch") is not True
            or (mode == "slow-ik") != ("ik_fade" in ck)
            or type(ck["iteration"]) is not int or ck["iteration"] < 1
            or spec.get("student_clock") != clock or spec.get("gait_schedule") != COURSE_VERSION
            or spec.get("initialization") != "random" or spec.get("source_iteration") != 0
            or spec.get("source_sha256") is not None or cfg.get("seed") != spec.get("seed")):
        raise ValueError("Invalid fixed V5 clock or action contract")
    with MJCF.open("rb") as robot:
        if cfg.get("robot_sha256") != hashlib.file_digest(robot, "sha256").hexdigest():
            raise ValueError("Wrong robot for slow Trot")
    if (cfg.get("contact_cone") != "elliptic" or cfg.get("vision_seed_mode") != "layout"
            or cfg.get("fan_fov_deg") != 112 or cfg.get("finish_lead_m") != .15
            or spec.get("num_envs") != cfg["num_envs"] or spec.get("steps") != cfg["steps"]
            or spec.get("layout_iters") != cfg["layout_iters"]
            or spec.get("risk_field_detach_memory") is not True or spec.get("risk_grad_mode") != "isolated"):
        raise ValueError("Invalid slow Trot sensor or rollout configuration")
    from .v5_course import Course
    Course.restore(ck)
    return mode
