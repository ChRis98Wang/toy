"""Tensor CLF and tracking terms in the environment-local world frame.

All quantities use SI units. Errors are nondimensionalized before evaluating V.
The CLF penalty is a training signal. Hybrid-system stability is unproven.
"""

from __future__ import annotations

import torch

from .model import CONTROL_DT as DT

# Also saved in the run manifest. Weights apply once per 20 ms policy step.
CONFIG = {
    "alpha": 4., "foot_m": .04, "com_m": .05, "attitude_rad": .12,
    "velocity_time_s": .1, "tracking_clip": 2., "speed_mps": .21,
    "progress_mps": .20, "touchdown_m": .03, "clearance_m": .020,
    "clearance_width_m": .012, "floor_n": 1., "toy_n": .5, "debounce_s": .020,
    "peak_weight": .01, "peak_clip_n": 200., "duration_weight": 5.,
    "weights": {
        "progress": 1.2, "speed_tracking": .80, "trunk_track": .55,
        "com_track": .55, "swing_track": .75, "touchdown_score": 2.5,
        "miss_count": -.75, "fore_slip": -.6, "wheel_side": -.4,
        "wheel_roll": -.2, "clearance_cost": -.35, "action_rate": -.06,
        "body_rate": -.05, "lateral_offset": -1.5, "collision_cost": -1.,
        "success_bonus": 10., "failure_cost": -8.,
    },
}


def energy(pos: torch.Tensor, vel: torch.Tensor, scale: float) -> torch.Tensor:
    """Return V for vectors of position and velocity errors.

    For z=[pos/s, vel/(10s)] choose z'=A z in normalized time t/0.1.
    A=[[0,1],[-1,-2]]. Solving A^T P+P A=-I offline gives
    P=[[1.5,0.5],[0.5,0.5]], a positive definite matrix (det=0.5).
    Use the same 2x2 block for each axis.
    """
    x, v = pos / scale, vel * (CONFIG["velocity_time_s"] / scale)
    return .5 * (1.5 * x.square() + x * v + .5 * v.square()).sum(-1)


def attitude(R: torch.Tensor) -> torch.Tensor:
    """ZYX roll, pitch and yaw errors for a level, forward-facing torso."""
    return torch.stack((torch.atan2(R[:, 2, 1], R[:, 2, 2]),
                        torch.asin(-R[:, 2, 0].clamp(-1., 1.)),
                        torch.atan2(R[:, 1, 0], R[:, 0, 0])), -1)


class CLF:
    """Mask finite differences at any discontinuity of the physical reference."""

    def __init__(self, count, device, alpha=CONFIG["alpha"]):
        self.alpha = alpha
        self.previous = torch.zeros(count, 6, device=device)  # FL FR RL RR COM trunk
        self.active = torch.zeros_like(self.previous, dtype=torch.bool)
        self.ids = torch.zeros(count, 4, device=device, dtype=torch.long)
        self.contact = torch.zeros_like(self.ids, dtype=torch.bool)

    def reset(self, ids):
        self.active[ids] = False

    def step(self, s, refs, valid, plan_ids, contact, switched):
        p, v, c, dc = refs
        feet = energy(s["feet"] - p, s["foot_vel"] - v, CONFIG["foot_m"])
        com = energy(s["rom"][:, :3] - c, s["rom"][:, 3:6] - dc, CONFIG["com_m"])
        trunk = energy(attitude(s["R"]), s["omega"], CONFIG["attitude_rad"])
        values = torch.cat((feet, com[:, None], trunk[:, None]), dim=-1)
        active = torch.cat((valid, torch.ones_like(valid[:, :2])), dim=-1)
        values = torch.where(active, values, 0.)
        boundary = ((self.ids != plan_ids) | (self.contact != contact)
                    | (self.active[:, :4] != valid) | switched).any(-1)
        same = active & self.active & ~boundary[:, None]
        violation = ((values - self.previous) / DT + self.alpha * self.previous).relu()
        violation = torch.where(same, violation, 0.)
        self.previous = values
        self.active = active
        self.ids = plan_ids.clone()
        self.contact = contact.clone()
        # Average swing feet separately so attitude and CoM do not disappear
        # during swings. Limit the penalty on rare, very large initial errors.
        terms = torch.exp(-values) - (DT * violation).clamp_max(CONFIG["tracking_clip"])
        swing = (terms[:, :4] * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        return dict(swing_track=swing, com_track=terms[:, 4], trunk_track=terms[:, 5],
                    clf_violation=violation.sum(-1) / active.sum(-1))


def slip_costs(s, contact):
    """Separate rear lateral slip from rolling-direction slip at the contact."""
    geom = s["geometry"]
    axle = geom["axle"]
    wheel_omega = geom["carrier_omega"] + axle * s["rom"][:, 9:, None]
    # Centre of the lowest rim line. Include axle tilt in the rolling radius.
    down = torch.zeros_like(axle)
    down[..., 2] = -1.
    dot = (down * axle).sum(-1, keepdim=True)
    radial = torch.nn.functional.normalize(down - axle * dot, dim=-1)
    arm = .070 * radial + .015 * dot.sign() * axle
    velocity = geom["hub_velocity"] + torch.linalg.cross(wheel_omega, arm)
    lateral = torch.nn.functional.normalize(axle[..., :2], dim=-1)
    side = (velocity[..., :2] * lateral).sum(-1).abs()
    roll = (velocity[..., 0] * lateral[..., 1] - velocity[..., 1] * lateral[..., 0]).abs()
    fore = s["foot_vel"][:, :2, :2].norm(dim=-1)
    return ((fore * contact[:, :2]).mean(-1), (side * contact[:, 2:]).mean(-1),
            (roll * contact[:, 2:]).mean(-1))


def clearance_cost(s, toys):
    """Distance proxy for body spheres and obstacle boxes or capped cylinders."""
    if not toys.shape[1]:
        return torch.zeros_like(s["base"][:, 0])
    probes = s.get("body", s["feet"])
    radius = s.get("radius", .022)
    count = len(probes)
    # Limit temporary allocations for dense, large-batch scenes.
    span = max(1, 2_000_000 // (toys.shape[1] * probes.shape[1]))
    minima = []
    for i in range(0, count, span):
        t = toys[i:i + span, None]
        x = probes[i:i + span, :, None]
        dx = (x[..., 0] - t[..., 0]).abs()
        dy = (x[..., 1] - t[..., 1]).abs()
        box = ((dx - t[..., 2]).relu().square() + (dy - t[..., 3]).relu().square()).sqrt()
        round_d = ((dx.square() + dy.square()).sqrt() - t[..., 2]).relu()
        d = torch.where(t[..., 5] == 1, box, round_d)
        z = (x[..., 2] - t[..., 4]).relu()
        gap = (d.square() + z.square()).masked_fill(t[..., 5] == 0, torch.inf).amin(-1).sqrt()
        r = radius[i:i + span] if torch.is_tensor(radius) and radius.ndim == 2 and len(radius) == count else radius
        minima.append((gap - r).amin(-1))
    return torch.sigmoid((CONFIG["clearance_m"] - torch.cat(minima)) / CONFIG["clearance_width_m"])


def task_reward(s, *, tracking, speed, delta_x, contact, landing, err, missed,
                penalty, clearance, action, previous, goal, fail):
    """One 20 ms reward. The simulator adapter accounts for dt exactly once."""
    fore, side, roll = slip_costs(s, contact)
    progress = (delta_x / (CONFIG["progress_mps"] * DT)).clamp(-1., 1.) * (speed > 0)
    pace = torch.exp(-((s["v"][:, 0] - speed).square() + s["v"][:, 1].square()) / CONFIG["speed_mps"]**2)
    td = torch.where(landing, torch.exp(-(err / CONFIG["touchdown_m"]).square()), 0.).sum(-1)
    terms = dict(**tracking, progress=progress, speed_tracking=pace,
                 fore_slip=fore, wheel_side=side, wheel_roll=roll,
                 clearance_cost=clearance, touchdown_score=td, miss_count=missed.float().sum(-1),
                 action_rate=(action - previous).square().mean(-1),
                 body_rate=s["omega"].square().sum(-1), lateral_offset=s["base"][:, 1].square(),
                 success_bonus=goal.float(), failure_cost=fail.float(),
                 collision_cost=penalty)
    score = sum(weight * terms[name] for name, weight in CONFIG["weights"].items())
    return score, terms
