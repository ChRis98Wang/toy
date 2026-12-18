"""World-locked steering targets for the straight Toy course."""

import math

import torch

from .course import FAN_HALF_WIDTH, FINISH
from .domain import sub_seed

GOAL_X = FINISH + 0.22
HALF_LANE = FAN_HALF_WIDTH - 0.25
NEAR, FAR = 0.55, 0.90
REACHED = 0.14
HALF_FAN = math.radians(30)
FORWARD_LIMIT = math.radians(50)
SECTOR = math.radians(20)
_MASK = (1 << 24) - 1  # Every key survives storage in a float32 rollout exactly.


def add_option(parser):
    parser.add_argument(
        "--waypoint-mode", choices=("straight", "fan"), default="straight",
        help="Use the fixed finish waypoint or sample successive forward targets within ±30 degrees.",
    )


def _uniform(key):
    # Carry the stream with the route so imagination, reordered batches and
    # asynchronous resets do not consume one another's draws.
    key = (1664525 * key + 1013904223) & _MASK
    return key, ((key >> 1).float() + 0.5) / (1 << 23)


def _sample(state, key):
    p, R = state[:2]
    x, y = p[..., 0], p[..., 1]
    yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0])
    remaining = (GOAL_X - x).clamp_min(0.)
    key, sector_draw = _uniform(key)
    key, radius_draw = _uniform(key)
    sector_draw, radius_draw = sector_draw.to(p.dtype), radius_draw.to(p.dtype)

    # At range r the lateral displacement is r*sin(angle), or remaining*tan(angle)
    # when the ray crosses the finish first. Inside the lane either limit can
    # make the ray feasible. Outside it both must permit a return into the lane.
    lane = HALF_LANE - 1e-5  # roundoff allowance
    margin = torch.stack((lane + y, lane - y), -1)
    outside = margin < 0
    at_range = (margin / torch.where(outside, FAR, NEAR)).clamp(-1., 1.).asin()
    at_finish = torch.atan2(margin, remaining[..., None])
    bound = torch.where(outside, at_range.minimum(at_finish), at_range.maximum(at_finish))
    right, left = bound.clamp_max(FORWARD_LIMIT).unbind(-1)

    # Express the feasible angular interval in units of a 20-degree sector.
    # Sample each nonempty sector equally, then uniformly within its intersection.
    start = yaw - HALF_FAN
    lo = ((-right - start) / SECTOR).clamp_min(0.)
    hi = ((left - start) / SECTOR).clamp_max(3.)
    first, stop = (lo + 1e-6).floor(), (hi - 1e-6).ceil()
    draw = sector_draw * (stop - first)
    bucket = first + draw.floor()
    angle = start + SECTOR * torch.lerp(lo.maximum(bucket), hi.minimum(bucket + 1), draw.frac())
    # A reversed heading or a robot facing out of the lane may have no legal ray.
    # If the finish is too close to regain the inset, turn inward as far as allowed.
    recover = torch.atan(-y / .70).clamp(-FORWARD_LIMIT, FORWARD_LIMIT)
    angle = torch.where((hi > lo) & (stop > first), angle, recover)

    s, c = angle.sin(), angle.cos()
    side = torch.where(s >= 0., y, -y)
    slope = s.abs().clamp_min(1e-7)
    to_finish = remaining / c
    minimum = ((-lane - side) / slope).clamp_min(NEAR)
    to_edge = (lane - side) / slope
    maximum = torch.where(to_finish <= to_edge, FAR, to_edge.clamp_max(FAR))
    radius = torch.lerp(minimum, maximum, radius_draw)
    # Shorten the whole vector on the last segment, preserving its heading.
    gx = (x + radius * c).clamp_max(GOAL_X)
    gy = y + radius.minimum(to_finish) * s
    return torch.stack((gx, gy, angle, x, y, key.to(p.dtype)), -1)


class FanSampler:
    """Only the initial key needs an RNG. All subsequent draws use the route."""

    def __init__(self, seed, paired, device):
        self.seed = sub_seed(seed, "fan-waypoint")
        self.paired = paired
        self.rng = torch.Generator(device=device).manual_seed(self.seed)

    @torch.no_grad()
    def initial(self, state):
        shape = state[0].shape[:-1]
        if self.paired:
            key = torch.full(shape, self.seed & _MASK, device=self.rng.device, dtype=torch.long)
        else:
            key = torch.randint(_MASK + 1, shape, device=self.rng.device, generator=self.rng)
        return _sample(state, key)


@torch.no_grad()
def advance(route, state):
    """Lock a target until reached or passed. Keep the finish target to episode end."""
    if route is None:
        return None
    delta = route[..., :2] - state[0][..., :2]
    reached = (delta.square().sum(-1) < REACHED**2) | (delta[..., 0] <= 0.)
    switch = reached & (route[..., 0] < GOAL_X)
    candidate = _sample(state, route[..., 5].long())
    return torch.where(switch[..., None], candidate, route)
