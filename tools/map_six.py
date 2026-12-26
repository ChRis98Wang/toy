"""Run matched E/I map experiments on six independent, operator-assigned GPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys

from . import map_six_report, mix_i_timeline as timeline
from .map_six_design import MAP_SLOTS as SLOTS, SUITES

batch = timeline.batch


def jobs(args):
    """Pin a generation of each source. A pending E report need not delay I."""
    planned, pinned, pending = {}, {}, set()
    suite = getattr(args, "suite", "map")
    continuous = getattr(args, "continuous", False)
    batch.require(len(set(args.gpus)) == len(args.gpus), "GPU list contains duplicates")
    batch.require(not args.out.is_relative_to(args.previous) and not args.previous.is_relative_to(args.out),
                  "Use a separate sibling output, outside the source experiment")
    for gpu in args.gpus:
        trial, arm = SUITES[suite][gpu]
        src, dst = args.previous / trial, args.out / f"{trial}-{arm}"
        if not (src / "report-1800.json").is_file():
            pending.add(trial)
            continue
        batch.require(not dst.is_symlink(), f"Use a dedicated output at {dst}")
        identity = timeline.inputs(src, dst, args.seed, args.policy, arm=arm, gpu=gpu, suite=suite,
                                   continuous=continuous)
        if continuous:
            timeline.continuous_targets(dst, args.through)
        checkpoint = identity["original_checkpoint"]
        if trial not in pinned:
            timeline.verify_training(src / "train", 1800, identity)
            pinned[trial] = checkpoint
        batch.require(pinned[trial] == checkpoint, f"{trial} source changed during preflight")
        manifest = dst / "timeline.json"
        if manifest.exists():
            batch.require(batch.read(manifest) == identity, f"Changed study at {dst}")
        else:
            batch.require(not dst.exists() or not any(dst.iterdir()), f"Occupied output at {dst}")
        print(f"GPU {gpu} · {dst.name} · {checkpoint[:12]} · through {args.through} · {args.policy}",
              flush=True)
        planned[gpu] = [sys.executable, "-m", "tools.mix_i_timeline", "run", "--registry",
                        "--trial", str(src), "--out", str(dst), "--arm", arm, "--gpu", str(gpu),
                        "--expected-checkpoint", checkpoint, "--seed", str(args.seed),
                        "--through", str(args.through), "--policy", args.policy, "--suite", suite]
        if continuous:
            planned[gpu].append("--continuous")
    for trial in sorted(pending):
        print(f"{trial}: missing {args.previous / trial / 'report-1800.json'}, group deferred. "
              "Run its GPUs separately when the original evaluation finishes.", file=sys.stderr)
    batch.require(planned, "No selected group has a completed 1800 report")
    return planned, pending


def run(planned, out, suite="map"):
    # The child checks again under a physical-UUID lock before its first simulator.
    devices = [batch.gpu_uuid(gpu) for gpu in planned]
    batch.require(len(set(devices)) == len(devices), "GPU indices resolve to duplicate devices")
    out.mkdir(exist_ok=True, parents=True)
    map_six_report.publish(out, suite)
    failed = []
    with ThreadPoolExecutor(max_workers=len(planned)) as pool:
        active = {pool.submit(subprocess.run, cmd, cwd=timeline.ROOT, check=True): gpu
                  for gpu, cmd in planned.items()}
        for future in as_completed(active):
            gpu = active[future]
            try:
                future.result()
            except (OSError, subprocess.CalledProcessError) as exc:
                print(f"GPU {gpu}: {exc}", file=sys.stderr)
                failed.append(gpu)
    map_six_report.publish(out, suite)
    return sorted(failed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "report"))
    parser.add_argument("--suite", choices=tuple(SUITES), default="map")
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", type=int, choices=tuple(SLOTS), default=list(SLOTS))
    parser.add_argument("--through", type=int, choices=timeline.STOPS, default=2400)
    parser.add_argument("--policy", choices=("fixed-budget", "screened"), default="screened")
    parser.add_argument("--continuous", action="store_true",
                        help="Fixed budget only. Train straight to --through before evaluating.")
    parser.add_argument("--seed", type=int, default=990101)
    args = parser.parse_args(argv)
    args.out = args.out.expanduser().resolve()
    slots = SUITES[args.suite]
    map_six_report.check_suite(args.out, args.suite)
    if args.action == "report":
        batch.require(any((args.out / f"{t}-{a}/timeline.json").exists() for t, a in slots.values()),
                      "No six-card studies here")
        map_six_report.publish(args.out, args.suite)
        return
    if not args.previous:
        parser.error("--previous is required for plan/run")
    args.previous = args.previous.expanduser().resolve(strict=True)
    if args.out.exists():
        allowed = {f"{t}-{a}" for t, a in slots.values()}
        allowed.update({f".{arm}.lock" for arm in list(allowed)})
        allowed.update({".map-six-report.lock", "comparisons.csv", "index.html"})
        batch.require(all(p.name in allowed for p in args.out.iterdir()), "Use a dedicated six-card output")
        batch.require(not any(args.out.iterdir()) or (args.out / ".map-six-report.lock").is_file(),
                      "Choose a new output directory, or the previous six-card directory")
    planned, pending = jobs(args)
    if args.action == "run":
        failed = run(planned, args.out, args.suite)
        if failed or pending:
            raise SystemExit(f"Review GPUs {failed}, deferred groups {sorted(pending)}. No automatic restart.")


if __name__ == "__main__":
    main()
