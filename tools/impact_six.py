"""Start the bounded E/I continuation and four matched impact pilots together."""
import argparse
import concurrent.futures
from pathlib import Path
import sys

if __package__:
    from . import impact_report, mix_i_batch as batch
else:
    import impact_report
    import mix_i_batch as batch

CONTINUE = {4: "E", 6: "I"}
PILOT = {1: "P", 3: "S", 5: "C0", 7: "W"}


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "resume"),
                        help="plan is read-only, run is fresh, resume only continues unfinished jobs")
    parser.add_argument("--previous", type=Path, required=True, help="Existing experiment with E, I and H directories")
    parser.add_argument("--out", type=Path, required=True, help="C0/P/S/W directory, existing only for resume")
    args = parser.parse_args(argv)
    args.previous = args.previous.expanduser().resolve(strict=True)
    args.out = args.out.expanduser().resolve()
    return args


def preflight(previous, out):
    """Validate all inputs before creating any worktrees. No CUDA in plan."""
    batch.require(not out.exists() and not out.is_relative_to(previous), "Use a new sibling output directory")
    h = previous / "H"
    original = batch.read(h / "manifest.json")
    for name, key in (("source.pt", "source"), ("teacher.pt", "teacher"), ("code/assets/t1.xml", "robot")):
        batch.require(batch.digest(h / name) == original[key], f"H snapshot changed: {name}")
    for gpu, key in CONTINUE.items():
        trial = previous / key
        report = batch.passed_report(trial, 300)
        saved = batch.read(trial / "manifest.json")
        batch.require(saved["branch"] == "experiment/toy-distill-" + batch.TRIALS[key][1]
                      and not (trial / "report-1800.json").exists()
                      and report["checkpoint"] == batch.digest(trial / "train/latest.pt"),
                      f"{key}: expected the passing, unchanged 300-iteration checkpoint")
        batch.check_snapshot(trial, saved)
        print(f"GPU {gpu} {key} 300 -> 1800, pinned {saved['ref'][:10]}", flush=True)
    args = argparse.Namespace(action="plan", out=out, runs=previous,
                              xml=h / "code/assets/t1.xml", teacher=h / "teacher.pt",
                              mesh=Path(original["mesh"]) if original.get("mesh") else None,
                              source=[f"H={h / 'source.pt'}"])
    for gpu, key in PILOT.items():
        print(f"GPU {gpu} {key} 0 -> 300, additional costs: {batch.IMPACT_ARMS[key]}", flush=True)
    batch.prepare(args, PILOT.values())
    return args


def _unfinished(previous, out):
    """Never fall back to fresh training or relaunch an already reported job."""
    slots, ok = {}, True
    reference = batch.read(previous / "H/manifest.json")
    control = batch.read(out / "C0/manifest.json")
    for gpu, key in {**CONTINUE, **PILOT}.items():
        pilot = gpu in PILOT
        trial = (out if pilot else previous) / key
        info = batch.read(trial / "manifest.json")
        if pilot:
            batch.require(info["ref"] == control["ref"] and info["branch"] == batch.IMPACT_BRANCH
                          and info["impact_terms"] == batch.IMPACT_ARMS[key]
                          and all(info[k] == reference[k] for k in ("source", "robot", "teacher")),
                          f"{key}: mismatched experiment")
        else:
            batch.require(info["branch"] == "experiment/toy-distill-" + batch.TRIALS[key][1],
                          f"{key}: mismatched branch")
        target = 300 if pilot else 1800
        result = trial / f"report-{target}.json"
        if result.exists():
            report = batch.read(result)
            batch.require(report["health"]["through"] == target, f"Invalid report at {result}")
            print(f"{key}: skipping completed {target} ({report['verdict']})", flush=True)
            ok = ok and report["verdict"] == "pass"
            continue
        batch.require((trial / "train/latest.pt").is_file(), f"{key}: missing checkpoint, refusing fresh run")
        batch.check_snapshot(trial, info)
        slots[gpu] = key
    return slots, ok


def _publish(out):
    table = out / "impact-300.csv"
    if not table.exists() and all((out / k / "report-300.json").exists() for k in PILOT.values()):
        impact_report.main(["--out", str(out), "--csv", str(table)])
        sys.stdout.flush()


def run(args, previous):
    # No reassignment, eviction, retry or promotion of a failed arm.
    resume = args.action == "resume"
    slots, ok = _unfinished(previous, args.out) if resume else ({**CONTINUE, **PILOT}, True)
    devices = {batch.gpu_uuid(gpu) for gpu in slots}
    batch.require(len(devices) == len(slots), "Each job requires a distinct physical GPU")
    if not resume:
        args.out.mkdir(parents=True, exist_ok=False)
        args.action = "pilot"
        batch.prepare(args, PILOT.values())
    if not slots:
        _publish(args.out)
        return ok
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slots)) as pool:
        pending = {pool.submit(batch.run_group, gpu, [key], previous if gpu in CONTINUE else args.out,
                               1800 if gpu in CONTINUE else 300, False): key for gpu, key in slots.items()}
        remaining = set(PILOT.values()).intersection(slots.values())
        if not remaining:
            _publish(args.out)
        for future in concurrent.futures.as_completed(pending):
            key = pending[future]
            try:
                ok = future.result() and ok
            except Exception as exc:
                print(f"{key}: {exc}", file=sys.stderr, flush=True)
                ok = False
            if key in remaining:
                remaining.remove(key)
                if not remaining:
                    _publish(args.out)
    return ok


def main(argv=None):
    options_ = options(argv)
    prepared = options_ if options_.action == "resume" else preflight(options_.previous, options_.out)
    if options_.action != "plan" and not run(prepared, options_.previous):
        raise SystemExit("Review the per-arm verdicts and logs. No further stages were started.")


if __name__ == "__main__":
    main()
