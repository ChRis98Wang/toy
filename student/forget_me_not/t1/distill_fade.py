"""Opt-in joint-training objective. No actor state or simulator inputs."""
from .distill_protocol import SINGLE_LOCK, check_conditioned_mix_i

VERSION = "student_lock_v1"
# Absolute Mix I iterations. A fork, pause, map change or resume never resets the ramp.
KNOTS = ((500, 1.), (1500, .5), (3000, .1), (6000, 0.))


def teacher_scale(iteration, *, stable_joint=False):
    """Multiplier of teacher-target losses, independent of lane assignment."""
    if type(iteration) is not int or iteration < 0:
        raise ValueError("Expected a non-negative absolute training iteration")
    knots = tuple((2 * step, weight) for step, weight in KNOTS) if stable_joint else KNOTS
    if iteration <= knots[0][0]:
        return knots[0][1]
    for (a, left), (b, right) in zip(knots, knots[1:]):
        if iteration <= b:
            return (left * (b - iteration) + right * (iteration - a)) / (b - a)
    return 0.


def validate(cfg):
    """Only tagged, swept I-Anchored or Single-Lock joint checkpoints may opt in."""
    check_conditioned_mix_i(cfg)
    profile = cfg.get("action_profile")
    if (cfg.get("fade_distill") != VERSION or not cfg.get("candidate_lock")
            or not cfg.get("ppo") or cfg.get("dr_profile") != "deploy"
            or cfg.get("vision_dr") != "v25" or not cfg.get("progressive_dr")
            or not (profile == SINGLE_LOCK or
                    (profile == "conditioned" and cfg.get("risk_map_mode") == "anchored"))):
        raise ValueError("Fade requires Single-Lock or I-Anchored with the original deploy/V25 schedule")
