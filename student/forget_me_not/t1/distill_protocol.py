"""Inference switches shared by training, packed replay, evaluation and deployment."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Actions:
    evidence: str
    candidate: bool
    risk: bool


@dataclass(frozen=True)
class ActorInputs:
    temporal: str
    spatial: bool
    write_risk: bool = False
    side_history: bool = False
    map_history: bool = False
    wheel_risk: bool = False

    @property
    def has_risk_memory(self):
        return self.write_risk or self.side_history or self.map_history


# Stable order for TensorBoard and the six-card experiment.
SPATIAL_ACTOR = "spatial_actor"
K_MODES = {
    "full": ActorInputs("cumulative", True),
    "lite": ActorInputs("cumulative", False),
    "pure": ActorInputs("off", False),
    "space": ActorInputs("off", True),
    "lead": ActorInputs("lead", False),
    "lead-space": ActorInputs("lead", True),
    "memory": ActorInputs("off", False, write_risk=True),
    "concat": ActorInputs("off", False, side_history=True),
    "map-concat": ActorInputs("off", False, map_history=True),
    "wheel-risk": ActorInputs("off", False, map_history=True, wheel_risk=True),
}
K_INPUTS = tuple(K_MODES)
# The original launcher is a fixed six-arm study. Extra single-card variants
# must not change card assignment or the numeric IDs of existing runs.
K_SIX = ("full", "lite", "pure", "space", "lead", "lead-space")
SINGLE_LOCK = "single_lock"
MARKER = "_single_lock_v1"
CONDITIONED = ("conditioned", SINGLE_LOCK)

PROFILES = {
    "base": Actions("off", False, False),
    "latest": Actions("latest", True, False),
    "history": Actions("all", True, False),
    "full": Actions("all", True, True),
    "conditioned": Actions("all", True, True),
    SINGLE_LOCK: Actions("all", True, True),  # Keep spatial risk in the 49-way ranking.
}
DEFAULT = dict(A="base", B="history", C="latest", D="history", E="full", F="full", H="conditioned")


def protocol_config(variant, source, resume):
    """Never silently disable learned corrections on an existing policy."""
    from .candidate_risk import LOCK_VERSION

    if "k_inputs" in source and (variant != "K" or source["k_inputs"] not in K_INPUTS):
        raise ValueError("Unknown or misplaced K actor inputs")
    if variant == "K" or source.get("action_profile") == SPATIAL_ACTOR:
        if not resume or variant != "K" or source.get("action_profile") != SPATIAL_ACTOR:
            raise ValueError("Mix K requires its own spatial-actor checkpoint")
        # Preserve the exact original config for pre-ablation K resumes.
        result = dict(action_profile=SPATIAL_ACTOR)
        if "k_scratch" in source:
            result["k_scratch"] = source["k_scratch"]
        if "k_inputs" in source:
            result["k_inputs"] = source["k_inputs"]
        return result
    if variant == "H":
        if (resume or source) and source.get("action_profile") != "conditioned":
            raise ValueError("Mix H needs fresh training or a conditioned checkpoint")
        return dict(action_profile="conditioned", candidate_lock=LOCK_VERSION, candidate_use_risk=True)
    if resume and "action_profile" not in source:
        return {}
    # A transfer of an earlier policy with an existing trained spatial or risk
    # path must preserve it. New heads on legacy A/B/C start at zero.
    default = "full" if source.get("future_risk") or source.get("foot_memory") else DEFAULT[variant]
    name = source.get("action_profile", default)
    if name == SINGLE_LOCK and (not resume or variant != "F"):
        raise ValueError("Single-lock training requires an explicit Mix I fork or its resume")
    if name not in PROFILES or (name == "conditioned" and variant not in ("E", "F")):
        raise ValueError("Unknown spatial action profile")
    return dict(action_profile=name, candidate_lock=LOCK_VERSION, candidate_use_risk=PROFILES[name].risk)


def packet_history(cfg):
    """Timestamped sensor history does not require a discrete foot planner."""
    return bool(cfg.get("candidate_lock")) or cfg.get("action_profile") == SPATIAL_ACTOR


def check_conditioned_mix_i(cfg):
    from .mix_i import VERSION
    if (cfg.get("mix_i") != VERSION or cfg.get("mixed_variant") != "F"
            or cfg.get("plan_action") or cfg.get("candidate_use_risk") is not True
            or not cfg.get("risk_windows") or cfg.get("risk_field_mode") != "future"
            or cfg.get("field_rank") != "swept_v1" or cfg.get("ppo_reward") != "impact_v3"):
        raise ValueError("Single-lock requires a conditioned Mix I student with swept risk and impact_v3")


def migrate_single_lock(ck):
    """Mark a previously validated I payload. Keep weights and Adam parameter order intact."""
    import torch

    cfg = ck["config"]
    check_conditioned_mix_i(cfg)
    if cfg.get("action_profile") != "conditioned" or MARKER in ck["student"]:
        raise ValueError("Expected an unmodified conditioned student")
    ck["config"] = dict(cfg, action_profile=SINGLE_LOCK)
    ck["student"][MARKER] = torch.ones((), dtype=torch.uint8)


def restore_actions(model, cfg):
    """Rebuild non-parameter switches from the saved inference contract."""
    name = cfg.get("action_profile")
    if name is None:
        if "candidate_lock" in cfg:
            raise ValueError("Missing locked candidate action profile")
        return
    from .candidate_risk import LOCK_VERSION
    profile = PROFILES.get(name)
    if (profile is None or cfg.get("candidate_lock") != LOCK_VERSION or
            cfg.get("candidate_use_risk") is not profile.risk or model.candidates is None
            or model.future_risk is None or model.foot_memory is None
            or model.candidates.conditioned != (name in CONDITIONED)):
        raise ValueError("Inconsistent spatial action profile")
    if name == SINGLE_LOCK:
        check_conditioned_mix_i(cfg)
        # A persistent marker prevents switching the controller by editing only metadata.
        import torch
        model.register_buffer(MARKER, model.home.new_ones((), dtype=torch.uint8))
    model.foot_memory.stationary_bootstrap = True
    model.foot_memory.read_mode = profile.evidence
    model.candidates.ablate = not profile.candidate
    model.foot_memory.action_enabled = name != SINGLE_LOCK
    model.future_risk.enabled = profile.risk and name != SINGLE_LOCK
    model.action_profile = name


def prepare_actions(model, config, frequency):
    """Add a new scorer or upgrade the existing scorer without dropping weights."""
    if model.candidates is None:
        model.enable_candidates(frequency, locked=True, use_risk=config["candidate_use_risk"],
                                conditioned=config["action_profile"] in CONDITIONED)
    else:
        model.candidates.set_lock(use_risk=config["candidate_use_risk"])
    restore_actions(model, config)
