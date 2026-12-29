"""Opt-in joint-training objective. No actor state or simulator inputs."""
from .distill_protocol import K_MODES, SINGLE_LOCK, SPATIAL_ACTOR, check_conditioned_mix_i

VERSION = "student_lock_v1"
SPATIAL_VERSION = "spatial_joint_v1"
# Absolute Mix I iterations. A fork, pause, map change or resume never resets the ramp.
KNOTS = ((500, 1.), (1500, .5), (3000, .1), (6000, 0.))


def teacher_scale(iteration, *, stable_k=False):
    """Multiplier of teacher-target losses, independent of lane assignment."""
    if type(iteration) is not int or iteration < 0:
        raise ValueError("Expected a non-negative absolute training iteration")
    knots = tuple((2 * step, weight) for step, weight in KNOTS) if stable_k else KNOTS
    if iteration <= knots[0][0]:
        return knots[0][1]
    for (a, left), (b, right) in zip(knots, knots[1:]):
        if iteration <= b:
            return (left * (b - iteration) + right * (iteration - a)) / (b - a)
    return 0.


def validate(cfg):
    """Guard each treatment against reactivating a different policy or teacher objective."""
    if "action_risk" in cfg:
        from .action_risk import MULTI, VERSION as ACTION_RISK
        if cfg["action_risk"] == MULTI and cfg.get("k_inputs") != "full":
            raise ValueError("Sole map requires K-Motion Full")
        if cfg["action_risk"] not in (ACTION_RISK, MULTI) or "motion_k" not in cfg:
            raise ValueError("Unknown action-risk contract or missing K-Motion")
    if "v5_foot_rank" in cfg:
        from .foot_rank import VERSION as FOOT_RANK
        if (cfg["v5_foot_rank"] != FOOT_RANK or cfg.get("v4_bias") != "normal"
                or cfg.get("profile") != "compact"):
            raise ValueError("Invalid V5 four-foot trajectory contract")
    if "v4_bias" in cfg:
        from .landing_bank import TRAJECTORY_VERSION
        if cfg["v4_bias"] not in ("normal", "off") or cfg.get("parallel_footholds") != TRAJECTORY_VERSION:
            raise ValueError("V4 requires isolated ten-query trajectory risk")
    if "parallel_footholds" in cfg:
        from .action_risk import MULTI
        from .landing_bank import PARALLEL_VERSION, PATH_VERSION, TRAJECTORY_VERSION
        legacy = cfg["parallel_footholds"] == PARALLEL_VERSION and cfg.get("action_risk") == MULTI
        path = (cfg["parallel_footholds"] in (PATH_VERSION, TRAJECTORY_VERSION)
                and "action_risk" not in cfg
                and "motion_k" in cfg and cfg.get("k_inputs") == "full")
        if cfg["parallel_footholds"] == TRAJECTORY_VERSION and cfg.get("risk_grad_mode") != "isolated":
            raise ValueError("Trajectory Risk requires isolated supervision")
        if (not (legacy or path)
                or cfg.get("risk_field_detach_memory") is not True
                or cfg.get("action_profile") != SPATIAL_ACTOR):
            raise ValueError("Parallel footholds require isolated spatial supervision on K-Motion Full")
    if "risk_grad_mode" in cfg:
        from .k_motion import RISK_GRAD_SCALES
        if ("motion_k" not in cfg or cfg["risk_grad_mode"] not in RISK_GRAD_SCALES
                or (cfg.get("risk_field_detach_memory") and "parallel_footholds" not in cfg)):
            raise ValueError("Invalid K-Motion risk gradient contract")
    if "motion_k" in cfg:
        from .k_motion import VERSION as MOTION
        if cfg["motion_k"] != MOTION or "stable_k" not in cfg:
            raise ValueError("K-Motion requires its original architecture and guarded updates")
    if "stable_k" in cfg or "k_clean_warning" in cfg:
        from .lead_warning import CLEAN_VERSION, VERSION as LEAD_VERSION
        from .mix_i import STABLE_K
        if (cfg.get("stable_k") != STABLE_K or cfg.get("action_profile") != SPATIAL_ACTOR
                or cfg.get("k_scratch") is not True or cfg.get("early_warning") != LEAD_VERSION
                or cfg.get("k_clean_warning") != CLEAN_VERSION or cfg.get("ppo", {}).get("epochs") != 1
                or not cfg.get("ppo", {}).get("target_kl", 0.) > 0.):
            raise ValueError("Stable K requires its original PPO guard and clean warning objective")
    if cfg.get("action_profile") == SPATIAL_ACTOR:
        from .mix_i import VERSION as MIX_I
        from .risk_field import VERSION as ANCHORED
        inputs = cfg.get("k_inputs", "full")
        if not isinstance(inputs, str) or inputs not in K_MODES:
            raise ValueError("Unknown K actor inputs")
        if K_MODES[inputs].has_risk_memory and cfg.get("k_scratch") is not True:
            raise ValueError(f"K-{inputs.title()} requires a scratch K run or its own resume")
        if "k_scratch" in cfg and (cfg["k_scratch"] is not True or "initial_student" in cfg
                                  or "k_inputs" not in cfg or cfg.get("layout_iters") != 25
                                  or cfg.get("steps") != 128 or cfg.get("progressive_timeout") is not False):
            raise ValueError("Scratch K must start without student transfer and keep its original timing")
        if (cfg.get("fade_distill") != SPATIAL_VERSION or cfg.get("mixed_variant") != "K"
                or cfg.get("mix_i") != MIX_I or cfg.get("adaptive_distill") != "adaptive_v2"
                or not cfg.get("ppo") or cfg.get("ppo_reward") != "impact_v3"
                or cfg.get("dr_profile") != "deploy" or cfg.get("vision_dr") != "v25"
                or not cfg.get("progressive_dr") or not cfg.get("risk_windows")
                or cfg.get("risk_map_mode") != "anchored" or cfg.get("risk_field") != ANCHORED
                or cfg.get("risk_field_mode") != "future" or cfg.get("field_rank") != "off"
                or cfg.get("plan_action") or cfg.get("risk_weight", 0.) != 0.
                or any(k in cfg for k in ("candidate_lock", "candidate_use_risk",
                                           "candidate_rank_weight", "candidate_bce_weight"))):
            raise ValueError("Mix K requires anchored joint-only PPO with deployment randomization")
        return
    check_conditioned_mix_i(cfg)
    profile = cfg.get("action_profile")
    if (cfg.get("fade_distill") != VERSION or not cfg.get("candidate_lock")
            or not cfg.get("ppo") or cfg.get("dr_profile") != "deploy"
            or cfg.get("vision_dr") != "v25" or not cfg.get("progressive_dr")
            or not (profile == SINGLE_LOCK or
                    (profile == "conditioned" and cfg.get("risk_map_mode") == "anchored"))):
        raise ValueError("Fade requires Single-Lock or I-Anchored with the original deploy/V25 schedule")
