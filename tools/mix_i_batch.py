"""Run independent, bounded Toy trials from pinned branches. No auto-restart or GPU eviction."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if __package__:
    from .mix_i_recovery import prepare_checkpoint
    from .mix_i_quality import IMPACT_ARMS, LEVELS, check_run, compare
else:
    from mix_i_recovery import prepare_checkpoint
    from mix_i_quality import IMPACT_ARMS, LEVELS, check_run, compare

ROOT = Path(__file__).resolve().parents[1]
# source prefix, target branch suffix. H and I deliberately share an initialization.
TRIALS = {
    "E": ("risk-field-gpu4-", "mix-e"),
    "F": ("risk-wide-gpu3-", "mix-f"),
    "RF": ("risk-field-gpu7-", "mix-f-risk-field"),
    "H": ("mix-h-gpu5-", "mix-h"),
    "HW": ("mix-h-warmup-gpu1-", "mix-h-warmup"),
    "M": ("memory-m-", "memory-m"),
    "I": ("mix-h-gpu5-", "mix-i"),
}
# H pre-PPO snapshots, with the same policy architecture on every arm.
IMPACT_BRANCH = "experiment/toy-distill-memory-m"
COMMON = ["--num-envs", "1024", "--batch-envs", "32", "--steps", "128",
          "--until", "50000", "--seed", "31517"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def jobs(spec):
    groups, seen = {}, set()
    for part in spec.split(","):
        gpu, sep, key = part.partition(":")
        require(sep and (key in TRIALS or key in IMPACT_ARMS) and gpu.isdecimal() and key not in seen,
                f"Expected unique GPU:trial entries, got {part}")
        seen.add(key)
        groups.setdefault(int(gpu), []).append(key)
    return groups


def source(runs, key, overrides):
    if key in overrides:
        return Path(overrides[key]).expanduser().resolve(strict=True)
    paths = sorted(runs.glob(TRIALS[key][0] + "*/latest.pt"))
    require(len(paths) == 1, f"{key}: found {len(paths)} matching runs under {runs}. "
            f"Select a single --source {key}=/path/to/latest.pt")
    return paths[0].resolve()


def check_source(key, ck):
    cfg = ck["config"]
    variant = key if key in ("E", "F") else "F" if key == "RF" else "H"
    require("optimizer" in ck and cfg.get("sync_read") and cfg.get("mixed_variant") == variant
            and cfg.get("adaptive_distill") == "adaptive_v2" and not cfg.get("ppo")
            and cfg.get("teacher_iteration") == 22408 and cfg.get("teacher_toys") == 80 and cfg.get("gait") == "trot-precision"
            and cfg.get("vision_dr") == "v25" and ck["iteration"] > 0,
            f"{key}: need a complete pre-PPO adaptive {variant} Trot latest.pt, V25 and teacher 80")
    require((ck["profile"] == "m") == (key == "M"), f"{key}: unexpected student size")
    if variant == "H":
        warm = cfg["mixed_schedule"].get("perception_warmup", False)
        require(key == "M" or warm == (key == "HW"), f"{key}: wrong H warmup history")
    if key in ("E", "F", "RF"):
        require(bool(cfg.get("risk_windows")) and bool(cfg.get("risk_field")) == (key != "F")
                and cfg.get("risk_field_mode", "future") == "future",
                f"{key}: use F Wide for F, F Field for RF, E Field for E")


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def pin(path, dst):
    # A running source may atomically replace latest.pt during preparation.
    # Copy via an open descriptor before fingerprinting. Never reread the live file.
    with path.open("rb") as src, dst.open("xb") as out:
        shutil.copyfileobj(src, out)


def prepare(args, keys):
    import torch

    overrides = dict(item.split("=", 1) for item in args.source)
    require(set(overrides) <= set(TRIALS), "Unknown source key")
    if set(keys).intersection(IMPACT_ARMS):
        require("H" in overrides and args.teacher, "Impact arms require --source H=... and --teacher")
    if "H" in overrides and ("H" not in keys or args.action == "plan"):
        overrides.setdefault("I", overrides["H"])
    xml = args.xml.resolve(strict=True)
    robot = digest(xml)
    shared = None
    prepared = {}
    for key in sorted(keys):
        arm = key in IMPACT_ARMS
        branch = IMPACT_BRANCH if arm else "experiment/toy-distill-" + TRIALS[key][1]
        ref = git("rev-parse", "--verify", "refs/remotes/origin/" + branch + "^{commit}")
        require("impact_v3" in git("show", ref + ":student/forget_me_not/t1/distill.py"),
                f"{branch} is stale. Fetch the seven current experiment branches first")
        if arm:
            require(ref == git("rev-parse", "HEAD") and
                    "--impact-terms" in git("show", ref + ":student/forget_me_not/t1/distill.py"),
                    "Launch the impact controls from the fetched memory-m commit")
        if key == "I" and "H" in prepared and "I" not in overrides and args.action == "pilot":
            src, teacher = args.out / "H/source.pt", args.out / "H/teacher.pt"
        else:
            src = source(args.runs, "H" if arm else key, overrides)
            teacher = args.teacher or src.with_name("frozen_teacher.pt")
        trial = args.out / key
        if args.action == "pilot":
            trial.mkdir(parents=True, exist_ok=False)
            pin(src, trial / "source.pt")
            src = trial / "source.pt"
            pin(teacher, trial / "teacher.pt")
            teacher = trial / "teacher.pt"
        ck = torch.load(src, map_location="cpu", weights_only=True)
        check_source(key, ck)
        cfg = ck["config"]
        fingerprint = digest(teacher)
        require(fingerprint == cfg["teacher_sha256"] and robot == cfg["robot_sha256"],
                f"{key}: teacher or robot differs from source")
        require(shared in (None, fingerprint), "Choose sources with the same frozen teacher")
        shared = fingerprint
        mesh = bool(cfg.get("vision_geometry", {}).get("robot_mesh_sha256"))
        require(not mesh or args.mesh, f"{key}: provide --mesh with the original STL directory")
        if mesh:
            signature = hashlib.sha256()
            for leg in ("FL", "FR", "RL", "RR"):
                for link in ("HIP_ROLL", "HIP_PITCH", "KNEE", "FOOT"):
                    name = f"{leg}_{link}_Link.STL"
                    signature.update(name.encode() + b"\0" + digest(args.mesh / name).encode())
            require(signature.hexdigest() == cfg["vision_geometry"]["robot_mesh_sha256"], f"{key}: wrong mesh")
        info = dict(branch=branch, ref=ref, source=digest(src), iteration=ck["iteration"],
                    teacher=fingerprint, robot=robot, mesh=str(args.mesh.resolve(strict=True)) if mesh else None)
        if arm:
            info["impact_terms"] = IMPACT_ARMS[key]
            require(cfg.get("action_profile") == "conditioned", "Use a conditioned H source")
            for other in prepared.values():
                if "impact_terms" in other:
                    require((info["source"], ref) == (other["source"], other["ref"]),
                            "Impact arms need identical frozen H weights and code")
        print(f"{key} {branch}@{ref[:8]} step={ck['iteration']} source={info['source'][:10]} "
              f"teacher={fingerprint[:10]} mesh={mesh}", flush=True)
        prepared[key] = info
        if args.action == "pilot":
            git("worktree", "add", "--detach", str(trial / "code"), ref)
            asset = trial / "code/assets/t1.xml"
            asset.parent.mkdir(exist_ok=True)
            asset.symlink_to(xml)
            write(trial / "manifest.json", info)
        del ck
    if "H" in prepared and "I" in prepared:
        require(prepared["H"]["source"] == prepared["I"]["source"],
                "H and I must use a single frozen H source for this control. Pause writes or use a snapshot.")


def gpu_uuid(index):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    def query(*args):
        return subprocess.check_output(["nvidia-smi", "-i", str(index), *args,
                                        "--format=csv,noheader,nounits"], text=True).strip()
    uid, free, total = query("--query-gpu=uuid,memory.free,memory.total").split(", ")
    if visible is not None:
        require(any(x.strip() in (str(index), uid) for x in visible.split(",")),
                f"GPU {index} is outside CUDA_VISIBLE_DEVICES")
    require(not query("--query-compute-apps=pid") and int(free) >= .9 * int(total),
            f"GPU {index} is busy. No process was stopped")
    return uid


def command(trial, uid, name, args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uid, PY=sys.executable)
    code = trial / "code"
    log = trial / (name + ".log")
    print(f"{trial.name}: {name} -> {log}", flush=True)
    with log.open("a") as out:
        proc = subprocess.run(["bash", "distill.sh", *map(str, args)], cwd=code, env=env,
                              stdout=out, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"{name} exited {proc.returncode}. Inspect {log}")


def assess(trial, uid, ck, tag, mesh, *, seed=890001, layouts=3):
    summary = {}
    expected_seeds = list(range(seed, seed + layouts))
    expected_sha = digest(ck)
    for n in LEVELS:
        folder = trial / f"eval-{tag}-{n}"
        result = folder / "evaluation.json"
        if not result.exists():
            if folder.exists():
                raise RuntimeError(f"Incomplete evaluation {folder}. Move it aside before retrying")
            command(trial, uid, folder.name, ["eval", ck, "--eval-full-dr", "--eval-mix-i-dr",
                    "--toys", n, "--layouts", layouts, "--seed", seed, "--num-envs", 128,
                    "--start-mode", "standard", "--out", folder, *mesh])
        record = read(result)
        results = record.get("results", [])
        require(len(results) == 1 and results[0].get("sha256") == expected_sha, f"Stale result at {folder}")
        # compare() checks full DR and pair consistency. Two cached evaluations
        # can agree with each other while both violating the requested protocol.
        rows = results[0].get("layouts", [])
        require(record.get("toys") == n and record.get("num_envs") == 128
                and record.get("start_mode") == "standard"
                and [row.get("seed") for row in rows] == expected_seeds
                and all(row.get("start_mode", "standard") == "standard" for row in rows)
                and not any(record.get(k) for k in ("ablate_plan", "ablate_risk", "ablate_candidate"))
                and record.get("depth_probe", "normal") == "normal"
                and record.get("memory_probe", "full") == "full",
                f"Unexpected evaluation protocol at {folder}")
        summary[n] = record
    return summary


def verdict(deltas, through):
    # Screening thresholds for this experiment, never a deployment criterion.
    require(set(deltas) == set(LEVELS), "Missing one or more evaluation levels")
    # Require both a material absolute increase and a >10% relative increase.
    # compare() reports zero reduction for a zero baseline, even on a new hit.
    def worse(d, key, floor):
        if d[key] <= floor:
            return False
        reduction = d[key + "_reduction"]
        return reduction == 0 or reduction < -.10 - 1e-12

    regressed = [n for n, d in deltas.items() if d["goal_rate"] < -.05 or d["fall_rate"] > .02
                 or d["gentle_goal_rate"] < -.05 or d["first_forward_mps"] < -.05
                 or worse(d, "events_per_episode", .1) or worse(d, "mean_peak_n", 5.)]
    improved = [n for n, d in deltas.items() if n >= 24 and d.get("paired_wins", 0) >= 2
                and d["events_per_episode_reduction"] >= .10 and d["mean_peak_n_reduction"] >= .05
                and d.get("wheel_hard_rate", 1) <= 0]
    if regressed:
        return f"review: regression at {regressed}"
    if through >= 1800 and len(improved) < 2:
        return "review: no consistent reduction of collisions and force at 24/48/80"
    return "pass"


def check_snapshot(trial, info):
    code = trial / "code"
    require(git("-C", str(code), "rev-parse", "HEAD") == info["ref"]
            and not git("-C", str(code), "status", "--porcelain", "--untracked-files=no")
            and digest(code / "assets/t1.xml") == info["robot"], f"Code or robot changed in {code}")
    src, teacher = trial / "source.pt", trial / "teacher.pt"
    require(digest(src) == info["source"] and digest(teacher) == info["teacher"], "Snapshot changed")


def recheck(trial, uid):
    """Paired holdout at the original and 300 checkpoints. Never change a gate."""
    info = read(trial / "manifest.json")
    check_snapshot(trial, info)
    report = read(trial / "report-300.json")
    src, export = trial / "source.pt", trial / "student-300.pt"
    target = trial / "recheck-300.json"
    require(not target.exists() and report["health"]["through"] == 300, f"Check {target}")
    # Old reports did not fingerprint student.pt. Use all original evaluation
    # records to identify the exported policy even after training has continued.
    student = digest(export)
    for n in LEVELS:
        result, = read(trial / f"eval-300-{n}/evaluation.json")["results"]
        require(result["sha256"] == student and result["iteration"] == 300, "Recheck student mismatch")
    mesh = ["--robot-mesh-dir", info["mesh"]] if info["mesh"] else []
    protocol = dict(seed=890101, layouts=6)
    base = assess(trial, uid, src, "holdout-0", mesh, **protocol)
    now = assess(trial, uid, export, "holdout-300", mesh, **protocol)
    delta = {n: compare(base[n], now[n]) for n in LEVELS}
    write(target, dict(**protocol, source=info["source"], student=student, delta=delta,
                       original_verdict=report["verdict"], holdout_screen=verdict(delta, 300)))
    print(trial.name, "holdout only", verdict(delta, 300), target, flush=True)
    return True


def passed_report(trial, through):
    """Reapply the current regression screen to a previously approved handoff."""
    report = read(trial / f"report-{through}.json")
    require(report["verdict"] == "pass", f"{trial.name}: {report['verdict']}")
    require(report["health"]["through"] == through and not report["health"].get("inactive_terms"),
            f"{trial.name}: invalid health report")
    delta = {int(n): row for n, row in report["delta"].items()}
    decision = verdict(delta, through)
    require(decision == "pass", f"{trial.name}: updated {through} screen: {decision}")
    return report


def run_trial(trial, uid, through, *, audit=False):
    info = read(trial / "manifest.json")
    terms = IMPACT_ARMS.get(trial.name)
    require(info.get("impact_terms") == terms and (terms is None or info["branch"] == IMPACT_BRANCH),
            f"Unexpected trial objective at {trial}")
    check_snapshot(trial, info)
    src, teacher = trial / "source.pt", trial / "teacher.pt"
    mesh = ["--robot-mesh-dir", info["mesh"]] if info["mesh"] else []
    train = trial / "train"
    result = trial / f"report-{through}.json"
    require(not result.exists(), f"Already checked {result}")
    previous = {1800: 300, 50000: 1800}.get(through)
    if previous:
        checked = passed_report(trial, previous)
    if not (train / "latest.pt").exists():
        require(through == 300 and not train.exists(), "Use a new empty run directory")
        launch = ["mix-i", src, "--teacher", teacher, "--teacher-iteration", 22408, "--teacher-toys", 80,
                  "--out", train]
        if terms:
            launch.extend(["--impact-terms", *terms])
    else:
        last = train / "latest.pt"
        step = prepare_checkpoint(trial, info, through, previous,
                                  checked["checkpoint"] if previous else None, audit=audit)
        if terms and step == previous:
            # Recheck legacy per_leg_v1 runs that had no activation gate.
            check_run(train, step, impact_terms=terms)
        launch = [] if step == through else ["resume", "--resume", last,
                                             "--preset", "trot-precision-sync", "--fast-distill"]
    require(not (audit and launch), "audit requires a completed pilot checkpoint")
    if launch:
        command(trial, uid, f"train-{through}", [*launch, *COMMON, "--stop-after", through, *mesh])
    health = (check_run(train, through) if terms is None else
              check_run(train, through, impact_terms=terms, require_active=False))
    import torch
    if torch.load(train / "student.pt", weights_only=True, map_location="cpu")["iteration"] != through:
        raise ValueError(f"Stale student export at {train}, expected iteration {through}")
    export = trial / f"student-{through}.pt"
    if not export.exists():
        pin(train / "student.pt", export)
    require(digest(export) == digest(train / "student.pt"), "Student changed during evaluation")
    base = assess(trial, uid, src, 0, mesh)
    now = assess(trial, uid, export, through, mesh)
    delta = {n: compare(base[n], now[n]) for n in LEVELS}
    decision = verdict(delta, through)
    if health["min_gpu_margin_mib"] is None:
        decision = "review: missing GPU usage"
    elif health["min_gpu_margin_mib"] < 1536:
        decision = "review: less than 1536 MiB observed GPU margin"
    if health.get("inactive_terms"):
        decision = f"review: no PPO activations for {health['inactive_terms']}"
    write(result, dict(health=health, delta=delta, verdict=decision, student=digest(export),
                       checkpoint=digest(train / "latest.pt")))
    print(trial.name, decision, result, flush=True)
    return decision == "pass"


def run_group(gpu, keys, out, through, audit, *, holdout=False):
    uid = gpu_uuid(gpu)
    require(uid.startswith("GPU-") and "/" not in uid, "Expected a physical GPU UUID")
    lockdir = Path(tempfile.gettempdir()) / f"toy-mix-i-{os.getuid()}"
    lockdir.mkdir(mode=0o700, exist_ok=True)
    success = True
    with (lockdir / uid).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for key in keys:
            require(gpu_uuid(gpu) == uid, "GPU assignment changed")
            trial = out / key
            try:
                with (trial / "run.lock").open("a") as guard:
                    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    if holdout:
                        recheck(trial, uid)
                    else:
                        success = run_trial(trial, uid, through, audit=audit) and success
            except Exception as exc:
                print(f"{key} GPU {gpu}: {exc}", file=sys.stderr, flush=True)
                success = False
    return success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "pilot", "recover", "audit", "recheck", "handoff", "train"))
    parser.add_argument("--jobs", required=True, help="1:HW,3:F,4:E,5:H,7:RF,6:I or 0:M or 1:P,3:S,5:C0,7:W. Reuse an index to queue.")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", action="append", default=[], metavar="TRIAL=/path/to/latest.pt")
    parser.add_argument("--xml", type=Path, default=ROOT / "assets/t1.xml")
    parser.add_argument("--teacher", type=Path, help="Shared alternative to each source's frozen_teacher.pt")
    parser.add_argument("--mesh", type=Path)
    args = parser.parse_args()
    args.out = args.out.expanduser().resolve()
    groups = jobs(args.jobs)
    if args.action in ("plan", "pilot"):
        if args.action == "pilot":
            for gpu in groups:
                gpu_uuid(gpu)
        prepare(args, [key for group in groups.values() for key in group])
        if args.action == "plan":
            return
    if args.action == "recover":
        for group in groups.values():
            for key in group:
                require((args.out / key / "train/latest.pt").is_file(), f"{key}: no pilot checkpoint to recover")
    through = dict(pilot=300, recover=300, audit=300, recheck=300, handoff=1800, train=50000)[args.action]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(groups)) as pool:
        futures = {pool.submit(run_group, gpu, keys, args.out, through, args.action == "audit",
                               holdout=args.action == "recheck"): gpu
                   for gpu, keys in groups.items()}
        ok = True
        for future in concurrent.futures.as_completed(futures):
            try:
                ok = future.result() and ok
            except Exception as exc:
                print(f"GPU {futures[future]}: {exc}", file=sys.stderr)
                ok = False
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
