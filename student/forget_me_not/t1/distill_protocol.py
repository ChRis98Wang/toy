"""Inference switches shared by training, packed replay, evaluation and deployment."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Actions:
    evidence: str
    candidate: bool
    risk: bool


# The FMN trunk, memory dimensions, auxiliary losses and DR are shared.
# B and E also retain their existing separate plan heads.
PROFILES = {
    "base": Actions("off", False, False),
    "latest": Actions("latest", True, False),
    "history": Actions("all", True, False),
    "full": Actions("all", True, True),
    "conditioned": Actions("all", True, True),
}
DEFAULT = dict(A="base", B="history", C="latest", D="history", E="full", F="full", H="conditioned")


def protocol_config(variant, source, resume):
    """Never silently disable learned corrections on an existing policy."""
    from .candidate_risk import LOCK_VERSION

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
    if name not in PROFILES or (name == "conditioned" and variant not in ("E", "F")):
        raise ValueError("Unknown spatial action profile")
    return dict(action_profile=name, candidate_lock=LOCK_VERSION, candidate_use_risk=PROFILES[name].risk)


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
            or model.candidates.conditioned != (name == "conditioned")):
        raise ValueError("Inconsistent spatial action profile")
    model.foot_memory.stationary_bootstrap = True
    model.foot_memory.read_mode = profile.evidence
    model.candidates.ablate = not profile.candidate
    model.future_risk.enabled = profile.risk
    model.action_profile = name


def prepare_actions(model, config, frequency):
    """Add a new scorer or upgrade the existing scorer without dropping weights."""
    if model.candidates is None:
        model.enable_candidates(frequency, locked=True, use_risk=config["candidate_use_risk"],
                                conditioned=config["action_profile"] == "conditioned")
    else:
        model.candidates.set_lock(use_risk=config["candidate_use_risk"])
    restore_actions(model, config)
