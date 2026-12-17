"""Differentiable foot geometry and timing for continuing T1 walking (FL FR RL RR)."""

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
    wheel: float = 1.
    allow_demote: bool = True

    @classmethod
    def for_update(cls, iteration):
        # Use the one-based update number, including on resume and layout changes.
        if iteration <= WARMUP_UPDATES:
            return cls(.20, .10, .20, .20, allow_demote=False)
        if iteration < 3000:
            u = (iteration - WARMUP_UPDATES) / (3000 - WARMUP_UPDATES)
            return cls(.20 + .40 * u, .10 + .50 * u, .20 + .50 * u, .20 + .50 * u)
        if iteration < 5000:
            u = (iteration - 3000) / 2000
            return cls(.60 + .40 * u, .60 + .40 * u, .70 + .30 * u, .70 + .30 * u)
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


class GaitEnvelope:
    """Soft bounds on measured feet. Never synthesize actions or restrict the IK search."""

    def __init__(self, gait, nominal, neutral_y):
        cat = gait.name == "cat-smooth"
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
    """Score each leg's soft clock and keep a missing stance foot close to the floor."""
    miss = (expected - contact).square()
    # If the WM contact gate is saturated, a hovering foot still has a height gradient.
    firm = ((expected - .65) / .35).relu()
    floating = firm * _excess(z, .004)
    return .9 * miss.mean(-1) + .4 * miss.amax(-1) + 12. * floating.mean(-1)


def landing_cost(gait, next_phase, tracking, valid):
    """Track a locked world point even when the policy skips the scheduled touchdown."""
    # Score only the end of swing and the 80 ms lock after nominal touchdown.
    # A foot can travel freely through mid-swing. The triangular weight is
    # independent of predicted contact, so unloading cannot erase a large error.
    dt = (gait._leg_phase(next_phase) - (1. - gait.duty)) / gait.hz
    before = min(.080, .5 * (1. - gait.duty) / gait.hz)
    window = (1. - torch.where(dt < 0., -dt / before, dt / .080)).relu()
    return .65 * (window * valid * tracking / .040).sum(-1)


def approach_cost(probes):
    """Warn every approaching limb separately, including the two passive wheels."""
    # Probe order from robot.toy_probes: forefeet, front shanks, distal ends,
    # hubs, 5 rim samples per wheel, rear shanks, thighs and base.
    front = probes[..., :6].unflatten(-1, (3, 2)).amin(-2)
    rims = probes[..., 8:18].unflatten(-1, (2, 5)).amin(-1)
    rear = torch.minimum(rims, torch.minimum(probes[..., 6:8], probes[..., 18:20]))
    gap = torch.cat((front, rear), -1)
    return .40 * torch.sigmoid((.020 - gap) / .010).sum(-1)
