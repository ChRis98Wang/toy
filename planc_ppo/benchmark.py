"""Isolated teacher PPO smoke run and environment-count sweep.

Each process starts from scratch. Component timings are totals per PPO update.
candidate_ms and force_ms are inside plan_ms. Many stages overlap env_step_ms.
real_steps_per_s counts individual environment decisions (ten physics steps
each), excluding startup and serialization. wall_s includes both.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean, median
import subprocess
import sys
from time import perf_counter


TASK = "QYRO-T1-PLANC-Teacher-v0"
TIMES = ("physics_ms", "candidate_ms", "force_ms", "plan_ms", "observe_ms", "contact_decode_ms", "contact_ms",
         "reward_ms", "env_step_ms", "collect_ms", "update_ms", "iter_ms")


def summarize(path, size, warmup, iters):
    cfg = json.loads((path / "experiment.json").read_text())
    if (cfg["stage"] != "teacher" or cfg["domain"] != "isaaclab" or
            (cfg["physics_hz"], cfg["control_hz"]) != (500, 50) or
            cfg["num_envs"] != size or not cfg["experiment"]["profile"]):
        raise ValueError("Unexpected training configuration")
    rows = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
    if len(rows) != warmup + iters:
        raise ValueError(f"Expected {warmup + iters} updates, got {len(rows)}")
    for i, row in enumerate(rows, 1):
        if (row["iteration"] != i or row["num_envs"] != size or row["steps_per_env"] != 24
                or not math.isfinite(row["grad_norm"]) or (i == 1 and row["grad_norm"] <= 0)
                or row["iter_ms"] <= 0):
            raise ValueError(f"Invalid teacher update {i}")
        for key in TIMES:
            if key in ("candidate_ms", "force_ms", "contact_decode_ms") and key not in row:
                continue  # No replan in this rollout.
            if not math.isfinite(row[key]) or row[key] < 0:
                raise ValueError(f"Invalid timer {key} in update {i}")
    rows = rows[warmup:]
    counts = {key: sum(key in row for row in rows) for key in TIMES}
    avg = {key: fmean(row.get(key, 0.) for row in rows) if counts[key] else None for key in TIMES}
    durations = [row["iter_ms"] for row in rows]
    steps = size * 24 * len(rows)
    peaks = [row["peak_cuda_mib"] for row in rows if row["peak_cuda_mib"] is not None]
    if cfg["device"].startswith("cuda") and len(peaks) != len(rows):
        raise ValueError("Missing CUDA peak allocation")
    return dict(startup_s=cfg["experiment"]["startup_s"], mean=avg, timed_updates=counts,
                median_iter_ms=median(durations), max_iter_ms=max(durations),
                peak_cuda_mib=max(peaks, default=None), real_steps=steps,
                real_steps_per_s=1000 * steps / sum(durations))


def run(path, size, warmup, iters, forward):
    path.mkdir()
    cmd = [sys.executable, "-m", "planc_ppo.train", "--task", TASK, "--profile", "--out", str(path),
           "--num-envs", str(size), "--iters", str(warmup + iters), *forward]
    info = dict(run=path.name, num_envs=size, warmup=warmup, iters=iters, argv=cmd, ok=False)
    log = path / "process.log"
    start = perf_counter()
    try:
        print(f"Running {path.name}, output in {log}", flush=True)
        with log.open("x") as f:
            child = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False)
        info.update(wall_s=perf_counter() - start, returncode=child.returncode)
        child.check_returncode()
        summary = summarize(path, size, warmup, iters)
        json.dumps(summary, allow_nan=False)
        info.update(summary)
        info["ok"] = True
        print(f"{path.name} {info['real_steps_per_s']:.1f} steps/s", flush=True)
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError) as exc:
        info.update(error=f"{type(exc).__name__} {exc}")
        print(f"{info['error']} (see {log})", file=sys.stderr)
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
        epilog="Other teacher options pass through, e.g. --asset T1.usd --device cuda:0 --toys 16")
    parser.add_argument("--out", type=Path, required=True, help="fresh sweep directory")
    parser.add_argument("--sizes", nargs="+", type=int, default=[512, 1024, 2048, 4096],
                        help="environment counts after the mandatory 64-environment update")
    parser.add_argument("--warmup", type=int, default=2, help="updates to discard at each size")
    parser.add_argument("--iters", type=int, default=5, help="measured updates per size")
    args, forward = parser.parse_known_args(argv)
    if args.iters <= 0 or args.warmup < 0 or min(args.sizes) <= 0 or len(set(args.sizes)) != len(args.sizes):
        parser.error("use positive unique sizes, positive iters and nonnegative warmup")
    if any(x.split("=")[0] in ("--num-envs", "--task", "--profile", "--resume") for x in forward):
        parser.error("benchmark controls task, profile and num-envs and requires fresh runs")
    if args.out.exists():
        parser.error("use a new output path")
    args.out.mkdir(parents=True)
    results = []
    jobs = [("smoke64", 64, 0, 1)] + [(f"env{n}", n, args.warmup, args.iters) for n in args.sizes]
    for name, size, warmup, iters in jobs:
        report = run(args.out / name, size, warmup, iters, forward)
        results.append(report)
        tmp = args.out / ".summary.tmp"
        tmp.write_text(json.dumps({"sizes": args.sizes, "results": results}, indent=2, allow_nan=False) + "\n")
        tmp.replace(args.out / "summary.json")
        if name == "smoke64" and not report["ok"]:
            break
    return int(any(not r["ok"] for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
