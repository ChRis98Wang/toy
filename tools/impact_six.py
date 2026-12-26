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
    parser.add_argument("action", choices=("plan", "run"), help="plan only reads inputs, run uses six idle GPUs")
    parser.add_argument("--previous", type=Path, required=True, help="Existing experiment with E, I and H directories")
    parser.add_argument("--out", type=Path, required=True, help="Fresh directory for C0/P/S/W")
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
        report = batch.read(trial / "report-300.json")
        saved = batch.read(trial / "manifest.json")
        batch.require(report["verdict"] == "pass" and report["health"]["through"] == 300
                      and saved["branch"] == "experiment/toy-distill-" + batch.TRIALS[key][1]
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


def run(args, previous):
    # No reassignment, eviction, retry or promotion of a failed arm.
    slots = {**CONTINUE, **PILOT}
    devices = {batch.gpu_uuid(gpu) for gpu in slots}
    batch.require(len(devices) == len(slots), "Each job requires a distinct physical GPU")
    args.out.mkdir(parents=True, exist_ok=False)
    args.action = "pilot"
    batch.prepare(args, PILOT.values())
    ok = True
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slots)) as pool:
        pending = {pool.submit(batch.run_group, gpu, [key], previous if gpu in CONTINUE else args.out,
                               1800 if gpu in CONTINUE else 300, False): key for gpu, key in slots.items()}
        remaining = set(PILOT.values())
        for future in concurrent.futures.as_completed(pending):
            key = pending[future]
            try:
                ok = future.result() and ok
            except Exception as exc:
                print(f"{key}: {exc}", file=sys.stderr, flush=True)
                ok = False
            if key in remaining:
                remaining.remove(key)
                if not remaining and all((args.out / k / "report-300.json").exists() for k in PILOT.values()):
                    # A reviewed arm still provides evidence. Publish the comparison
                    # locally as soon as all pilots finish, even if E/I are running.
                    impact_report.main(["--out", str(args.out), "--csv", str(args.out / "impact-300.csv")])
                    sys.stdout.flush()
    return ok


def main(argv=None):
    options_ = options(argv)
    prepared = preflight(options_.previous, options_.out)
    if options_.action == "run" and not run(prepared, options_.previous):
        raise SystemExit("Review the per-arm verdicts and logs. No further stages were started.")


if __name__ == "__main__":
    main()
