"""Reproduce the geometry-only rear-wheel scan without weights or robot assets.

Run python -m tools.teacher_v2_scan [--seed 2026] [--toys 96] [--headings 256].
Seed controls layout and XY draws. For each of --headings equally spaced yaw
angles in [-1, 1] radians, draw 49 independent positions per foot uniformly
over the fan course in metres. Count only the two rear wheels. The same draws
and headings are used for each suite and both planners. Veto percentages use
V1-legal rear centres as denominator. These are geometric samples, not IK-
reachable choices, simulated contact events, traversals or success rates.
"""

import argparse
import json
from types import SimpleNamespace

import torch

from t1.course import FAN_HALF_WIDTH, FINISH, START, layout
from t1.foothold_safety import footprint_safe


def scan(seed, toys, headings):
    points = torch.rand(headings, 4, 49, 2, generator=torch.Generator().manual_seed(seed))
    points[..., 0] = START + points[..., 0] * (FINISH - START)
    points[..., 1] = points[..., 1] * (2 * FAN_HALF_WIDTH) - FAN_HALF_WIDTH
    angles = torch.linspace(-1., 1., headings)
    R = torch.eye(3).repeat(headings, 1, 1)
    R[:, 0, 0] = R[:, 1, 1] = angles.cos()
    R[:, 0, 1], R[:, 1, 0] = -angles.sin(), angles.sin()
    results = {}
    for suite in ("rich", "varied", "unseen"):
        task = SimpleNamespace(toys=layout(seed, toys, "deploy", FAN_HALF_WIDTH, suite))
        old = footprint_safe(task, points, R)[:, 2:]
        task.teacher_v2 = True
        new = footprint_safe(task, points, R)[:, 2:]
        if (new & ~old).any():
            raise RuntimeError(f"V2 relaxed the V1 tire mask in {suite}")
        legal, vetoed = old.sum().item(), (old & ~new).sum().item()
        results[suite] = dict(rear_samples=old.numel(), v1_legal=legal, v2_vetoed=vetoed,
                              veto_pct=round(100 * vetoed / legal, 3) if legal else None)
    return dict(seed=seed, toys=toys, headings=headings, suites=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--toys", type=int, default=96)
    parser.add_argument("--headings", type=int, default=256)
    args = parser.parse_args()
    if args.headings < 2 or not 1 <= args.toys <= 128:
        parser.error("Use at least two headings and 1–128 toys")
    torch.set_num_threads(1)
    print(json.dumps(scan(args.seed, args.toys, args.headings), indent=2))
