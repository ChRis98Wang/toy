"""Differentiable foot geometry and timing for T1 walking (FL FR RL RR)."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .eth.rotations import yaw_mat

REWARD_VERSION = 4
WARMUP_UPDATES = 1000


@dataclass(frozen=True)
class TrainingSchedule:
    """One set of weights per update, shared by simulation and imagination."""

    gait: float = 1.
    target: float = 1.
    approach: float = 1.
    allow_demote: bool = True

    @property
    def wheel(self):
        return self.approach

    @classmethod
    def for_update(cls, iteration):
        # One-based learner update. Restoring the iteration restores the ramp.
        if iteration <= WARMUP_UPDATES:
            return cls(.20, .10, .20, allow_demote=False)
        if iteration < 3000:
            u = (iteration - WARMUP_UPDATES) / (3000 - WARMUP_UPDATES)
            return cls(.20 + .40 * u, .10 + .50 * u, .20 + .50 * u)
        if iteration < 5000:
            u = (iteration - 3000) / 2000
            return cls(.60 + .40 * u, .60 + .40 * u, .70 + .30 * u)
        return cls()


def local_feet(foot_xy, p, R):
    return (foot_xy - p[..., None, :2]) @ yaw_mat(R)[..., :2, :2]


def spans(local_xy):
    """Simultaneous signed front width, rear width and longitudinal span in metres."""
    x, y = local_xy.unbind(-1)
    return torch.stack((y[..., 0] - y[..., 1], y[..., 2] - y[..., 3],
                        x[..., :2].mean(-1) - x[..., 2:].mean(-1)), -1)


def _excess(delta, slack):
    """Quadratic over the first 2 cm outside a free band, then constant slope."""
    excess = (delta.abs() - slack).relu()
    return F.smooth_l1_loss(excess, torch.zeros_like(excess), beta=.020, reduction="none")


def _is_cat(gait):
    return getattr(gait, "name", "trot") in ("cat", "cat-smooth")


class GaitEnvelope:
    """Soft bounds on measured feet. Never synthesize actions or restrict the IK search."""

    def __init__(self, gait, nominal, neutral_y):
        cat = _is_cat(gait)
        # The four nominal touchdown points belong to DIFFERENT instants.
        # In particular, cat rear feet include opposite phases of a lateral sway.
        self.center = torch.stack((nominal[:, 0] - .5 * gait.stride, neutral_y), -1)
        self.span = spans(self.center)
        self.span_slack = nominal.new_tensor((.04, .025, .09) if cat else (.03, .03, .06))
        self.span_weight = nominal.new_tensor((.25, .55, .20) if cat else (.375, .375, .25))
        self.xy_slack = nominal.new_tensor((gait.stride * .5 + .040, .035))
        # A preference among legal offsets, not a new veto on evasive steps.
        self.y_shift = nominal[:, 1] - neutral_y

    def candidate_cost(self, offsets):
        dy = self.y_shift[:, None] + offsets[:, 1]
        return 40. * (dy.abs() - .030).relu().square()

    def cost(self, local_xy):
        # Signed differences also catch crossed feet. Individual bounds catch
        # two feet on the same side translating together with the width intact.
        pair = (_excess(spans(local_xy) - self.span, self.span_slack) * self.span_weight).sum(-1)
        leg = _excess(local_xy - self.center, self.xy_slack).sum(-1).mean(-1)
        return (pair + .7 * leg) / .105


def phase_cost(expected, contact, z):
    """Track all feet and the worst foot even if WM contact saturates."""
    error = (expected - contact).square()
    # Retain a direction through FK when a stance leg hovers or a wheel stays
    # planted in mid-swing. Fade out near exchange, allowing tracking delay.
    stance = ((expected - .70) / .30).relu()
    swing = ((.30 - expected) / .30).relu()
    height = stance * (z - .004).relu() + swing * (.015 - z).relu()
    # Half scale at 2 cm. Bound the extra cost without clipping the gradient.
    return .60 * error.mean(-1) + .25 * error.amax(-1) + .40 * (height / (.020 + height)).mean(-1)


def speed_error(gait, along, target):
    """Leave fast Cat room to shorten a step. Signed progress still rewards advance."""
    error = along - target
    if getattr(gait, "diagonal_overlap", False):
        return error.relu() - (.80 * target - along).relu()
    return error


def coordination_cost(gait, expected, contact):
    """Score load sharing from solver contacts or continuous WM probabilities."""
    if _is_cat(gait):
        # At handoff either exchanging leg can carry the third support.
        # Limit each leg's credit to its clock weight: a planted swing foot
        # cannot substitute for a missing support or earn a push toward ground.
        missing = (expected - contact).relu()
        supported = (expected - missing).sum(-1)
        # An intentionally airborne diagonal cannot carry a third support.
        # Require all scheduled load in that phase without pinning a swing leg.
        required = expected.sum(-1).clamp_max(3.) if getattr(gait, "diagonal_overlap", False) else 3.
        deficit = (required - supported).relu()
        return .90 * deficit / (1. + deficit) + .20 * missing.amax(-1).square()

    # Each diagonal follows its own soft clock, including the overlap between
    # beats. In stance correct the lighter partner, in swing the dragging one.
    front, rear = contact[..., :2], contact[..., 2:].flip(-1)
    required = expected[..., :2]
    missing = (required - torch.minimum(front, rear)).relu()
    dragging = (torch.maximum(front, rear) - required).relu()
    return .42 * missing.square().sum(-1) + .30 * dragging.square().sum(-1)
