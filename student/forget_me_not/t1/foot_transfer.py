"""V5 training-only veto for comparisons that move a toy hit to another leg."""

import torch

from .landing_geometry import PATH_ARMS
from .sole_field import CONTACT_N
from .trajectory_risk import HARD_N


@torch.no_grad()
def transfer_guard(trial, leg, alive, complete):
    """Return [group, hit i, safe j] eligibility, excluding the two control arms.

    The caller tests hit/safe labels for the intervened leg. Every other
    foot must independently retain or improve its set of toy events. Compare
    event thresholds, not peak magnitudes within a severity band.
    """
    if (leg.ndim != 1 or complete.shape != (len(leg), len(PATH_ARMS))
            or alive.ndim != 3 or alive.shape[1:] != complete.shape or not len(alive)):
        raise ValueError("Expected complete four-foot trials with two controls and ten queries")

    # Any censored or invalid window is ineligible on either side of a pair.
    # A valid prefix can still teach a positive through the separate BCE loss.
    sole_force = trial["sole_toy_peak_n"]
    peaks = (sole_force, trial.get("foot_toy_peak_n", sole_force),
             trial["leg_toy_peak_n"], trial["sole_surface_peak_n"])
    force = torch.stack([p[:, :, 2:] for p in peaks], -1)
    if force.shape != (*alive[:, :, 2:].shape, 4, 4):
        raise ValueError("Expected peak forces for all four feet")
    valid = complete[:, 2:] & (alive[:, :, 2:] & ~trial["fault"][:, :, 2:]).all(0)
    valid &= (torch.isfinite(force) & (force >= 0.)).all((0, 3, 4))
    valid &= torch.isfinite(trial["sole_xy"][:, :, 2:]).all((0, 3, 4))
    valid &= ((leg >= 0) & (leg < 4))[:, None]

    # Evaluate the whole fork, including rolling after initial touchdown.
    # The surface channel includes floor support and never defines a toy hit.
    sole, foot, limb = force[..., :3].amax(0).unbind(-1)
    foot = torch.maximum(sole, foot)  # Include toe and wheel sidewall outside the sole cone.
    peak = torch.maximum(foot, limb)
    events = torch.stack((sole > CONTACT_N, foot > CONTACT_N,
                          peak > CONTACT_N, peak > HARD_N), -1)
    other = torch.arange(4, device=leg.device) != leg[:, None]
    events &= other[:, None, :, None]
    added = (events[:, None, :] & ~events[:, :, None]).any((-2, -1))
    return valid[:, :, None] & valid[:, None, :] & ~added
