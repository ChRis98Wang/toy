"""Audit two deterministic, mirrored FL landing challenges on the actual planner grid.

The fixture is for phase zero and a 0.20 m/s command. The first FL decision
occurs after one 20 ms action. Audit both a base advancing by 4 mm at the
commanded speed and one still stationary at the decision. A single accepted
grid point does not imply a policy will execute the swing successfully.
"""
from __future__ import annotations

import argparse
import json

import torch

from .foothold import grid_candidates, safe_landing
from .model import CONTROL_DT
from .plan import Planner

SIDES = ("left", "right")
SPEED = .20
FREQUENCY = 1.65
DUTY = .60


def target(side):
    """FL target [x, y, z] in metres for a stationary base at first commit."""
    if side not in SIDES:
        raise ValueError("Select left or right for the unique FL challenge")
    lift = .5 * (DUTY - .50) / FREQUENCY
    until = lift + (1. - DUTY) / FREQUENCY - CONTROL_DT
    x = .18 + SPEED * (until + DUTY / FREQUENCY) - .055
    return x, .16615 + (.05 if side == "left" else -.05), 0.


def layout(side):
    """Five disjoint static boxes in the same SI row format as tasks.layout."""
    _, y, _ = target(side)

    def box(x1, x2, y1=.050, y2=.280, height=.008):
        return ((x1+x2)/2, (y1+y2)/2, (x2-x1)/2, (y2-y1)/2, height, 1)

    # Low bars leave room for the initial forefoot. The taller flanks delimit
    # a 66 x 72 mm opening and distinguish the two sides in the 9 x 9 height map.
    return [box(.110,.148), box(.212,.219), box(.286,.380),
            box(.220,.285, y2=y-.036, height=.021),
            box(.220,.285, y1=y+.036, height=.021)]


@torch.no_grad()
def audit(device="cpu"):
    """Check independent full-foot geometry, then run the coupled pair solver."""
    n = 4
    sides = SIDES * 2
    toys = torch.tensor([layout(side) for side in sides], device=device)
    speed = toys.new_full((n,), SPEED)
    yaw = toys.new_zeros(n)
    # Common upright decision pose for each pair, no state from future ticks.
    advance = speed * CONTROL_DT
    advance[2:] = 0.
    base = torch.stack((advance, yaw, toys.new_full((n,), .40584)), -1)
    feet = toys.new_tensor([[.182292,.16615,.00256], [.182292,-.16615,.00256],
                            [-.180,.134065,.00584], [-.180,-.134365,.00584]]).expand(n,-1,-1)
    state = toys.new_zeros(n, 11)
    state[:, 0] = advance
    state[:, 2] = .32
    state[:2, 3] = SPEED
    # Place the clock one decision before the first lift boundary.
    planner = Planner(n, device, frequency=FREQUENCY, duty=DUTY)
    planner.reset(torch.arange(n, device=device), phase=CONTROL_DT * FREQUENCY)
    delay = (.5 * (DUTY - .50) - planner.phase) / FREQUENCY
    until = delay + planner.duration
    _, _, _, grid, reachable, axle, _ = grid_candidates(
        base, yaw, speed, until, frequency=FREQUENCY, duty=DUTY)
    raw = safe_landing(grid, yaw, toys, axle=axle)[..., 0]
    guarded = safe_landing(grid, yaw, toys, axle=axle, margin=planner.margin)[..., 0]
    legal = guarded & reachable[..., 0]
    if not (raw[:2].sum(1) == 1).all() or not (legal.sum(1) == 1).all():
        raise RuntimeError("Unique FL geometry check failed")
    planner.prepare(base, yaw, feet, toys, speed, state)
    if planner.blocked.any() or not planner.valid[:, (0,3)].all():
        raise RuntimeError(f"Blocked FL/RR plan, reason codes {planner.reason.tolist()}")
    expected = toys.new_tensor([target(side) for side in sides])
    expected[:, 0] += advance
    torch.testing.assert_close(grid[..., 0, :][legal], expected, rtol=0, atol=1.e-6)
    torch.testing.assert_close(planner.goal_w[:, 0], expected, rtol=0, atol=1.e-6)
    rows = []
    for i, side in enumerate(sides):
        rows.append(dict(side=side, base_x_m=float(advance[i]), candidates=grid.shape[1],
                         clear_unpadded=int(raw[i].sum()), legal=int(legal[i].sum()),
                         index=int(legal[i].long().argmax()), fl_goal_m=planner.goal_w[i,0].tolist(),
                         rr_goal_m=planner.goal_w[i,3].tolist(), arc_m=float(planner.height[i,0])))
    return dict(margin_m=planner.margin, speed_mps=SPEED, cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    print(json.dumps(audit(parser.parse_args().device), indent=2))
