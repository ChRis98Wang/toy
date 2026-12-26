"""Paired, deterministic first-traversal tests for a frozen swept-field student."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

if __package__:
    from .mix_i_batch import ROOT, digest, pin, read, require, write
    from .mix_i_quality import compare
    from .risk_map_report import write_reports
else:
    from mix_i_batch import ROOT, digest, pin, read, require, write
    from mix_i_quality import compare
    from risk_map_report import write_reports


MODES = ("legacy", "anchored", "anchored-no-rank")
LEVELS = (48, 80)


def summarize(report, mode, fingerprint, toys, count, seeds):
    """Check actual switches and denominators before computing paired differences."""
    entry, = report["results"]
    require(entry["sha256"] == fingerprint, "Different student weights")
    require(report["eval_risk_map"] == mode and report["map_mode"] == mode.split("-")[0]
            and report["field_rank"] is (mode != "anchored-no-rank"), "Wrong risk-map intervention")
    require(report.get("student_only") is True and report.get("policy_overrides") == {"eval_risk_map": mode},
            "Missing pure student audit or unexpected policy override")
    rows = entry["layouts"]
    for row in rows:
        audit = row.get("control_audit", {})
        ticks = audit.get("control_ticks")
        require(audit.get("source") == "student.act" and audit.get("checked_at") == "before_actuator_delay"
                and type(ticks) is int and ticks > 0 and audit.get("teacher_commands") == 0
                and audit.get("student_commands") == ticks * count, "Missing or invalid student action counts")
    require(report["toys"] == toys and report["num_envs"] == count and report["sync_read"]
            and [r["seed"] for r in rows] == list(seeds), "Unexpected evaluation protocol")
    summary = dict(entry["summary"])
    for group in ("rear", "wheel"):
        key = group + "_hard_episodes"
        require(sum(r[key] for r in rows) == summary[key], f"Inconsistent {key}")
    dx = summary["first_dx_m"]
    summary["events_per_net_x_m"] = (summary["episodes"] * summary["events_per_episode"] / dx
                                     if dx > 0 else None)
    fields = [r.get("risk_field_report", {}) for r in rows]
    cells = sum(f.get("observed_cells", 0) for f in fields)
    summary["observed_cells"] = cells
    summary["observed_cell_brier"] = (sum(f["observed_cells"] * f["brier"] for f in fields
                                          if f.get("observed_cells")) / cells if cells else None)
    rear = sum(f.get("rear_cells", 0) for f in fields)
    near = sum(f.get("rear_near_cells", 0) for f in fields)
    summary["rear_observed_fraction"] = sum(f.get("rear_observed", 0) for f in fields) / rear if rear else None
    summary["rear_near_cells"] = near
    summary["rear_near_coverage"] = sum(f.get("rear_near_observed", 0) for f in fields) / near if near else None
    summary["rear_brier"] = (sum(f["rear_cells"] * f["rear_brier"] for f in fields
                                 if f.get("rear_cells")) / rear if rear else None)
    return summary


def run(args):
    source = args.student.expanduser().resolve(strict=True)
    out = args.out.expanduser().resolve()
    mesh = ["--robot-mesh-dir", args.robot_mesh_dir.expanduser().resolve(strict=True)] if args.robot_mesh_dir else []
    out.mkdir(parents=True, exist_ok=False)
    frozen = out / "frozen.pt"
    pin(source, frozen)
    fingerprint = digest(frozen)
    seeds = range(args.seed, args.seed + args.layouts)
    result = dict(sha256=fingerprint, seeds=list(seeds), num_envs=args.num_envs, levels={})
    for toys in LEVELS:
        records, summary = {}, {}
        for mode in MODES:
            folder = out / f"{toys}-{mode}"
            print(f"{toys} toys, {mode} -> {folder}", flush=True)
            cmd = ["bash", "distill.sh", "eval", frozen, "--eval-full-dr", "--eval-mix-i-dr",
                   "--eval-risk-map", mode, "--toys", toys, "--layouts", args.layouts,
                   "--seed", args.seed, "--num-envs", args.num_envs, "--start-mode", "standard",
                   "--vision-seed-mode", "layout", "--out", folder, *mesh]
            subprocess.run(list(map(str, cmd)), check=True, cwd=ROOT, env=dict(os.environ, PY=sys.executable))
            records[mode] = read(folder / "evaluation.json")
            summary[mode] = summarize(records[mode], mode, fingerprint, toys, args.num_envs, seeds)
        # compare also checks full DR, scene parity, faults and first-traversal counts.
        result["levels"][str(toys)] = dict(
            summary=summary, anchored_minus_legacy=compare(records["legacy"], records["anchored"]),
            rank_on_minus_off=compare(records["anchored-no-rank"], records["anchored"]),
        )
    result["student_only_verified"] = True
    write(out / "paired.json", result)
    write_reports(out, result)
    print(out / "paired.json", out / "paired.html", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("student", type=Path, help="E or I student.pt with active swept_v1 field")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--robot-mesh-dir", type=Path)
    parser.add_argument("--seed", type=int, default=890001)
    parser.add_argument("--layouts", type=int, default=3)
    parser.add_argument("--num-envs", type=int, default=128)
    args = parser.parse_args(argv)
    if args.seed < 0 or args.layouts < 1 or args.num_envs < 1:
        parser.error("Expected nonnegative seed and positive layouts and num-envs")
    run(args)


if __name__ == "__main__":
    main()
