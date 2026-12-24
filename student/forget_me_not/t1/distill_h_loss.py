"""Rollout-wide controller weighting for supervised Mix H actions."""

import torch


STUDENT_FLOOR = .60
MAX_STUDENT_GAIN = 4.


@torch.no_grad()
def balance_actions(weight, takeover, total):
    """Reserve mass for recovery from student states without erasing demos.

    Weights are non-negative. Invalid samples and reset edges already have
    zero weight. Each controller keeps the relative weights of its examples.
    If students already carry enough mass, just normalize. A missing controller
    receives no mass, and a rare autonomous sample can gain at most 4x.
    """
    if weight.ndim not in (2, 3) or weight.shape[:2] != takeover.shape or takeover.dtype != torch.bool:
        raise ValueError("Expected one controller per time and environment")
    demo = takeover[..., None] if weight.ndim == 3 else takeover
    student = weight.masked_fill(demo, 0.).sum()
    teacher = weight.masked_fill(~demo, 0.).sum()
    mass = student + teacher
    shift = (STUDENT_FLOOR * mass - student).clamp_min(0.).minimum((MAX_STUDENT_GAIN - 1.) * student)
    factor = torch.where(demo, 1. - shift / teacher.clamp_min(1.e-6), 1. + shift / student.clamp_min(1.e-6))
    return weight * factor * (total / mass.clamp_min(1.e-6))
