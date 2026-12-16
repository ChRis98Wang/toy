"""Reproduce the seed-101 target switch with straight-line motion and ideal contacts.

This is a geometry regression. No controller, world model or solver is run.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from t1 import plan as pl


@torch.no_grad()
def replay():
    from t1.task import Task

    baseline = Task(seed=101, toys=96, variant="A")
    task = Task(seed=101, toys=96, variant="B")
    phase = torch.tensor([0.0, 0.5])
    plan = pl.initial(task, 2, layout_id=101)
    p, R = torch.tensor([[0.0, 0.0, 0.4]]).repeat(2, 1), torch.eye(3).repeat(2, 1, 1)
    v, q = torch.zeros_like(p), task.home.repeat(2, 1)
    v[:, 0] = task.gait.speed
    S = p, R, v, torch.zeros_like(v), q, torch.zeros_like(q)
    rows = []
    commits = saturated = unreachable = 0
    for i in range(726):
        p[:, 0] = i * pl.DT * task.gait.speed
        decision = pl.prepare(task, S, phase, plan)
        old = plan["valid"]
        if not torch.equal(decision["goal_w"][old], plan["goal_w"][old]):
            raise AssertionError("An active world target changed")
        commits += int((decision["plan_id"] != plan["plan_id"]).sum())
        locked = decision["goal_w"][..., :2], decision["valid"]
        goals, _ = task.preview(p, R, locked)
        if not torch.equal(goals[locked[1]], locked[0][locked[1]]):
            raise AssertionError("A preview overwrote an active goal")
        action, ok = pl.teacher(task, S, phase, decision)
        saturated += int((action.abs() >= 1).sum())
        unreachable += int((~ok).sum())
        if decision["plan_id"][0, 0] == 9 and decision["valid"][0, 0]:
            # A and B use exactly the same pose. A uses the original full scan.
            rows.append([i, float(p[0, 0]), *baseline.safe_target(p, R)[0][0, 0].tolist(),
                         *goals[0, 0].tolist()])
        phase = task.advance(phase)
        plan, _ = pl.settle(decision, task.gait.clock(phase)[0])
    if len(rows) < 2:
        raise RuntimeError("The ninth left-front swing was not observed")
    trace = np.array(rows)
    jumps = np.linalg.norm(np.diff(trace[:, 2:].reshape(-1, 2, 2), axis=0), axis=-1) * 100
    i = int(jumps[:, 0].argmax())
    summary = dict(
        mode="geometry_only", seed=101, toys=96, leg="FL", phase=0.0, plan_id=9,
        ticks=trace[i:i+2, 0].astype(int).tolist(), base_x_m=trace[i:i+2, 1].round(6).tolist(),
        A_xy_m=trace[i:i+2, 2:4].round(6).tolist(), B_xy_m=trace[i, 4:].round(6).tolist(),
        A_max_jump_cm=round(float(jumps[:, 0].max()), 4),
        B_max_jump_cm=round(float(jumps[:, 1].max()), 4),
        full_replay=dict(phases=[0.0, 0.5], steps_per_phase=726, commits=commits,
                         saturated_axes=saturated, total_axes=726*2*12,
                         ik_invalid_legs=unreachable, total_legs=726*2*4),
    )
    return task.toys, trace, jumps, summary


def draw(toys, trace, jumps, summary, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    ink, muted, a, b = "#173043", "#516879", "#c24e20", "#007970"
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#adc1cc", "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted}):
        fig, (xy, steps) = plt.subplots(1, 2, figsize=(12, 5.8))
        fig.subplots_adjust(left=.072, right=.965, bottom=.22, top=.755, wspace=.25)
        fig.text(.07, .91, "One swing, two target selection rules", fontsize=20, weight="bold")
        fig.text(.07, .85, "QYRO T1   /   96 toys   /   Seed 101   /   Left front, swing 9   /   Start phase 0", color=muted)
        for toy in toys:
            patch = (Rectangle((toy.x-toy.a, toy.y-toy.b), 2*toy.a, 2*toy.b) if toy.kind == "box"
                     else Circle((toy.x, toy.y), toy.a))
            patch.set(facecolor="#dbe4ea", edgecolor="#94a8b5", linewidth=1.0)
            xy.add_patch(patch)
        xy.set(xlim=(1.02, 1.40), ylim=(.065, .315), xlabel="World X (m)", ylabel="World Y (m)")
        xy.set_aspect("equal")
        xy.plot(trace[:, 2], trace[:, 3], "o--", color=a, markersize=4, linewidth=1.6)
        xy.scatter(*trace[0, 4:], color=b, edgecolor="white", linewidth=1.3, marker="D", s=95, zorder=5)
        xy.annotate("A   Recomputed every tick", xy=trace[0, 2:4], xytext=(1.045, .264),
                    color=a, weight="bold", arrowprops=dict(arrowstyle="-", color=a))
        xy.annotate("B   Locked at lift", xy=trace[0, 4:], xytext=(1.21, .12),
                    color=b, weight="bold", arrowprops=dict(arrowstyle="-", color=b))
        xy.text(1.2024, .177, "Toy", ha="center", va="center", fontsize=9, weight="bold")
        ticks = trace[1:, 0]
        steps.set(xlabel="Decision tick (20 ms)", ylabel="Change in target XY (cm)", ylim=(-1, 23))
        steps.set_axisbelow(True)
        steps.grid(axis="y", color="#e0e8ed")
        steps.set_xticks(ticks[::2].astype(int))
        steps.plot(ticks, jumps[:, 0], "o-", color=a, markersize=5, label="A   Recomputed")
        steps.plot(ticks, jumps[:, 1], "D-", color=b, markersize=3.5, label="B   Locked")
        steps.legend(loc="upper left", frameon=False)
        steps.text(summary["ticks"][1], summary["A_max_jump_cm"] + 1.2,
                   f'{summary["A_max_jump_cm"]:.2f} cm', ha="center", color=a, weight="bold")
        steps.text(ticks[0] + .3, 2.1, f'B   {summary["B_max_jump_cm"]:.2f} cm', color=b, weight="bold")
        fig.text(.07, .078, "The dashed line connects successive targets. The physical foot path requires a separate test.", color=ink)
        fig.text(.07, .036, "Geometry replay with a 0.20 m/s base and ideal gait contacts. No dynamics or policy evaluation.", color=muted)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=175)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output PNG path")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("Choose a .png output path")
    torch.set_num_threads(1)
    toys, trace, jumps, summary = replay()
    draw(toys, trace, jumps, summary, args.output)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
