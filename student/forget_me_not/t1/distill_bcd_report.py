"""Report pure-student outcomes. Only subtract paired arms with matching provenance."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from .distill import digest
from .distill_bcd import CHECKS, DENSITIES, SEED
from .distill_holdout import _check
from .distill_protocol import DEFAULT, PROFILES


def outcome(file, plan, name, step, toys, fingerprint):
    row = json.loads(file.read_text())
    variant, arm = name.split("-")
    profile = DEFAULT[variant]
    expected = dict(train_teacher_sha256=plan["teacher_sha256"], train_robot_sha256=plan["robot_sha256"],
                    train_seed=plan["seed"], train_num_envs=plan["num_envs"], train_steps=128,
                    train_action_profile=profile, perception_warmup=arm == "warm", mixed_variant=variant,
                    foot_read=PROFILES[profile].evidence, plan_action=variant == "B", sync_read=True)
    if any(row.get(k) != v for k, v in expected.items()):
        raise ValueError("Student, seed, exposure budget or teacher mismatch")
    trial = SimpleNamespace(eval_teacher=False, seed=SEED, toys=toys, toy_shapes="rich",
                            fan_fov_deg=112, finish_lead_m=.15)
    entry = _check(row, trial, fingerprint)
    if entry["iteration"] != step:
        raise ValueError("Wrong comparison iteration")
    totals = entry["summary"]
    return row["vision_geometry"], dict(
        arrival_pct=100 * totals["goal_rate"], gentle_pct=100 * totals["gentle_goal_rate"],
        clean_pct=100 * totals["clean_goal_rate"], events=totals["events_per_episode"],
        peak_n=totals["mean_peak_n"], xy_cm=totals["landing_observed_error_cm"],
        coverage_pct=100 * totals["landing_coverage"])


def write_report(folder, plan):
    measurements, issues = {}, []
    for name in plan["trials"]:
        root = folder / name
        for step in CHECKS:
            if step > plan["stop_after"]:
                continue
            snap = root / f"probe-{step:06}.pt"
            if not snap.is_file():
                issues.append(f"{snap} missing")
                continue
            fingerprint = digest(snap)
            for toys in DENSITIES:
                file = root / "validation" / str(step) / str(toys) / "evaluation.json"
                variant, arm = name.split("-")
                try:
                    geometry, stats = outcome(file, plan, name, step, toys, fingerprint)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    issues.append(f"{file}: {exc}")
                    continue
                measurements.setdefault((variant, step, toys), {})[arm] = (geometry, stats)
    output = folder / "comparison.csv"
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["variant", "step", "toys", "arm", "arrival_pct", "gentle_pct", "clean_pct",
                         "events", "peak_n", "xy_cm", "coverage_pct"])
        for key, pair in sorted(measurements.items()):
            for arm, (_, stats) in pair.items():
                writer.writerow([*key, arm, *stats.values()])
            if set(pair) == {"warm", "joint"}:
                geometry, warm = pair["warm"]
                other, joint = pair["joint"]
                if geometry != other:
                    issues.append(f"{key}: different depth geometry")
                    continue
                writer.writerow([*key, "warm-minus-joint", *(warm[k] - joint[k] for k in warm)])
    print(f"Autonomous validation: {output}", flush=True)
    (folder / "validation-errors.json").write_text(json.dumps(issues, indent=2) + "\n")
    if issues:
        print(f"{len(issues)} missing or invalid evaluations. See validation-errors.json", flush=True)
    return issues


def main(argv=None):
    parser = argparse.ArgumentParser(prog="bash distill.sh bcd-report", description=__doc__)
    parser.add_argument("--toy-root", help=argparse.SUPPRESS)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    plan = json.loads((args.folder / "plan.json").read_text())
    if write_report(args.folder, plan):
        raise SystemExit("Partial report only. Some evaluations are missing or invalid.")


if __name__ == "__main__":
    main()
