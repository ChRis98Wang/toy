"""One student, one GPU. Replay the same frozen policy with selected information removed."""
import argparse
import csv
import json
import os
from pathlib import Path
import time

from . import distill
from .traversal_metrics import CSV_FIELDS

PROBES = {
    "full": (),
    "recent": ("--memory-probe", "recent"),
    "latest": ("--memory-probe", "latest"),
    "no-query": ("--memory-probe", "no-query"),
    "no-sole": ("--memory-probe", "no-sole"),
    "latest-spatial": ("--foot-read", "latest"),
    "no-risk-correction": ("--ablate-risk",),
}
SEED = 790001
LANES = 128


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toy-root", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--teacher", type=Path, help="Start one new M run with frozen Trot #22408")
    source.add_argument("--checkpoint", type=Path, help="Run only the matched M evaluation")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--batch-envs", type=int, default=32)
    parser.add_argument("--stop-after", type=int, choices=(800, 2000), default=2000)
    parser.add_argument("--robot-mesh-dir", type=Path, default=os.getenv("T1_MESH_DIR") or None)
    parser.add_argument("--densities", type=int, nargs="+", default=[4, 12], choices=(4, 8, 12, 16, 24, 32, 48, 64, 80))
    parser.add_argument("--layouts", type=int, default=3)
    parser.add_argument("--reuse-from", type=Path, help="Reuse matching probe reports read-only in a NEW evaluation directory")
    parser.add_argument("--keep-missing-40ms", action="store_true",
                        help="Keep legacy outcomes and leave unavailable near-window metrics blank")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.reuse_from and (not args.checkpoint or not (args.reuse_from / "probes").is_dir()):
        parser.error("--reuse-from requires --checkpoint and a previous directory containing probes/")
    if args.keep_missing_40ms and not args.reuse_from:
        parser.error("--keep-missing-40ms requires --reuse-from")
    if len(set(args.densities)) != len(args.densities) or args.layouts < 1:
        parser.error("Use distinct densities and at least one layout")
    if args.out is None:
        args.out = Path("runs") / time.strftime("memory-m-%Y%m%d-%H%M%S")
    return args


def checkpoint_path(args):
    return args.checkpoint or args.out / f"probe-{args.stop_after:06}.pt"


def commands(args):
    common = ["--toy-root", str(args.toy_root)]
    if args.robot_mesh_dir:
        common += ["--robot-mesh-dir", str(args.robot_mesh_dir)]
    if args.teacher:
        yield "train", None, [*common, "--toy-shapes", "rich", "--fan-fov-deg", "112", "--finish-lead-m", ".15",
                              "--fresh-mix", "--adaptive-mix", "--variant", "H", "--profile", "m",
                              "--perception-warmup", "--fast-distill", "--teacher", str(args.teacher),
                              "--teacher-iteration", "22408", "--teacher-toys", "80", "--seed", "31517",
                              "--num-envs", str(args.num_envs), "--steps", "128", "--batch-envs", str(args.batch_envs),
                              "--until", "50000", "--stop-after", str(args.stop_after),
                              "--profile-every", "25", "--out", str(args.out)]
    ck = checkpoint_path(args)
    for toys in args.densities:
        for name, probe in PROBES.items():
            folder = args.out / "probes" / str(toys) / name
            yield name, toys, [*common, "--eval-student", str(ck), "--eval-full-dr", "--toys", str(toys),
                               "--layouts", str(args.layouts), "--seed", str(SEED), "--num-envs", str(LANES),
                               "--out", str(folder), *probe]


def _brier(layouts, horizon):
    # Count only previously clear legs. Constant forecast uses the same population.
    clear = [row[f"forecast_{horizon}ms"]["previously_clear"] for row in layouts]
    count = sum(row["leg_windows"] for row in clear)
    if not count:
        raise ValueError("No previously clear leg windows")
    rows = [r for r in clear if r["leg_windows"]]
    rate = sum(r["hard"]["actual"] * r["leg_windows"] for r in rows) / count
    error = sum(r["hard"]["brier"] * r["leg_windows"] for r in rows) / count
    prediction = sum(r["hard"]["predicted"] * r["leg_windows"] for r in rows) / count
    return {f"clear_{horizon}_n": count, f"hard_{horizon}_brier": error,
            f"hard_{horizon}_rate": rate, f"hard_{horizon}_pred": prediction,
            f"hard_{horizon}_constant": rate * (1. - rate)}


def summarize(report, toys, name, layouts, digest, *, allow_missing_near=False):
    entry, = report["results"]
    rows, total = entry["layouts"], entry["summary"]
    expected = dict(profile="m", mode="student", toys=toys, eval_full_dr=True, dr="deploy",
                    sync_read=True, mixed_variant="H", contact_cone="elliptic",
                    finish_lead_m=.15, fan_fov_deg=112, toy_shapes="rich",
                    vision_dr="v25", vision_heavy_probability=1., physics_full_probability=1.,
                    start_mode="standard", episode_seconds=18, depth_probe="normal", num_envs=LANES,
                    vision_seed_mode="layout", ablate_candidate=False, ablate_plan=False,
                    memory_probe=name if name in ("recent", "latest", "no-query", "no-sole") else "full",
                    foot_read="latest" if name == "latest-spatial" else "all",
                    ablate_risk=name == "no-risk-correction")
    if (entry["sha256"] != digest or any(report.get(k) != v for k, v in expected.items())
            or [r["seed"] for r in rows] != list(range(SEED, SEED + layouts))
            or any(r["faults"] or r["episodes"] != LANES for r in rows)
            or total["episodes"] != layouts * LANES):
        raise ValueError(f"Unmatched or faulty M evaluation: {toys}/{name}")
    fields = ("goal_rate", "gentle_goal_rate", "clean_goal_rate", "events_per_episode", "mean_peak_n",
              "landing_observed_count", "landing_expected_count", "landing_coverage", "landing_observed_error_cm",
              "first_forward_mps", "candidate_lift_count", "candidate_safe_available_rate", "candidate_supported_safe_rate",
              "candidate_selected_rate", "candidate_safe_selected_rate", "candidate_touchdown_coverage",
              "candidate_touchdown_error_cm") + CSV_FIELDS
    missing = [r["seed"] for r in rows if r.get("forecast_40ms") is None]
    if missing and not allow_missing_near:
        raise ValueError(f"Missing forecast_40ms for {toys}/{name}, seeds={missing}")
    # Do not score a subset of layouts or substitute probabilities from another horizon.
    near = (dict(clear_40_n=None, hard_40_brier=None, hard_40_rate=None,
                 hard_40_pred=None, hard_40_constant=None) if missing else _brier(rows, 40))
    return dict(toys=toys, probe=name, iteration=entry["iteration"], sha256=digest,
                forecast_40ms_complete=not missing,
                **{k: total.get(k) for k in fields}, **near, **_brier(rows, 120))


def main(argv=None):
    args = options(argv)
    plan = list(commands(args))
    for name, toys, cmd in plan:
        distill.options(cmd)
        if args.dry_run:
            print(name, toys, *cmd)
    if args.dry_run:
        return
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Use a fresh output directory. For eval only, specify --checkpoint.")
    print(f"M experiment: {args.out}", flush=True)
    digest = None
    results = []
    for name, toys, cmd in plan:
        if name == "train":
            distill.main(cmd)
            continue
        if digest is None:
            model, meta = distill.read_student(checkpoint_path(args))
            if model.profile != "m" or meta["config"]["robot_sha256"] != distill.digest(args.toy_root / "assets/t1.xml"):
                raise ValueError("Expected an M policy and its original robot model")
            digest = meta["sha256"]
            iteration = meta["iteration"]
            geometry = meta["config"].get("vision_geometry")
            mix_i_dr = bool(meta["config"].get("mix_i"))
            del model, meta
        print(f"M eval: {toys} toys / {name}", flush=True)
        rel = Path("probes") / str(toys) / name / "evaluation.json"
        dest = args.out / rel
        source = args.reuse_from / rel if args.reuse_from else None
        reused = False
        if source and source.is_file():
            payload = source.read_bytes()
            report = json.loads(payload)
            entry, = report["results"]
            if (report.get("task") != distill.TASK or entry["iteration"] != iteration
                    or report.get("vision_geometry") != geometry or report.get("mix_i_dr") != mix_i_dr
                    or entry["summary"]["faults"] != 0):
                raise ValueError(f"Checkpoint, camera, DR or health mismatch: {source}")
            row = summarize(report, toys, name, args.layouts, digest, allow_missing_near=True)
            if row["forecast_40ms_complete"] or args.keep_missing_40ms:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as f:
                    f.write(payload)
                reused = True
                print(f"Reused {source}, complete 40ms: {row['forecast_40ms_complete']}", flush=True)
            else:
                print(f"Re-evaluating {toys}/{name} to collect forecast_40ms", flush=True)
        if not reused:
            distill.main(cmd)
            report = json.loads(dest.read_text())
            row = summarize(report, toys, name, args.layouts, digest)
        row["reused_report"] = reused
        if name == "full":
            base = row
        row.update(full_minus_probe_gentle_pp=100. * (base["gentle_goal_rate"] - row["gentle_goal_rate"]),
                   probe_minus_full_events=row["events_per_episode"] - base["events_per_episode"],
                   probe_minus_full_peak_n=row["mean_peak_n"] - base["mean_peak_n"])
        results.append(row)
        tmp = args.out / "memory.csv.tmp"
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(results)
        tmp.replace(args.out / "memory.csv")
    print(f"Completed matched M evaluations: {args.out / 'memory.csv'}", flush=True)


if __name__ == "__main__":
    main()
