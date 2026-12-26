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
    from .mix_i_quality import check_run, compare
else:
    from mix_i_quality import check_run, compare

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
LEVELS = (16, 24, 48, 80)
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
        require(sep and key in TRIALS and gpu.isdecimal() and key not in seen,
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
    if "H" in overrides and ("H" not in keys or args.action == "plan"):
        overrides.setdefault("I", overrides["H"])
    xml = args.xml.resolve(strict=True)
    robot = digest(xml)
    shared = None
    prepared = {}
    for key in sorted(keys):
        branch = "experiment/toy-distill-" + TRIALS[key][1]
        ref = git("rev-parse", "--verify", "refs/remotes/origin/" + branch + "^{commit}")
        require("impact_v3" in git("show", ref + ":student/forget_me_not/t1/distill.py"),
                f"{branch} is stale. Fetch the seven current experiment branches first")
        if key == "I" and "H" in prepared and "I" not in overrides and args.action == "pilot":
            src, teacher = args.out / "H/source.pt", args.out / "H/teacher.pt"
        else:
            src = source(args.runs, key, overrides)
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


def command(trial, uid, name, args, *, checkout=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uid, PY=sys.executable)
    code = checkout or trial / "code"
    log = trial / (name + ".log")
    print(f"{trial.name}: {name} -> {log}", flush=True)
    with log.open("a") as out:
        proc = subprocess.run(["bash", "distill.sh", *map(str, args)], cwd=code, env=env,
                              stdout=out, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"{name} exited {proc.returncode}. Inspect {log}")


def assess(trial, uid, ck, tag, mesh, *, seed=890001, layouts=3, checkout=None, vision_seed_mode=None):
    summary = {}
    vision = ["--vision-seed-mode", vision_seed_mode] if vision_seed_mode else []
    options = {"checkout": checkout} if checkout else {}
    for n in LEVELS:
        folder = trial / f"eval-{tag}-{n}"
        result = folder / "evaluation.json"
        if not result.exists():
            if folder.exists():
                raise RuntimeError(f"Incomplete evaluation {folder}. Move it aside before retrying")
            command(trial, uid, folder.name, ["eval", ck, "--eval-full-dr", "--eval-mix-i-dr",
                    "--toys", n, "--layouts", layouts, "--seed", seed, "--num-envs", 128,
                    "--start-mode", "standard", "--out", folder, *vision, *mesh], **options)
        record = read(result)
        require(record["results"][0]["sha256"] == digest(ck), f"Stale result at {folder}")
        summary[n] = record
    return summary


def verdict(deltas, through):
    # Screening thresholds for this experiment, never a deployment criterion.
    require(set(deltas) == set(LEVELS), "Missing one or more evaluation levels")
    regressed = [n for n, d in deltas.items() if d["goal_rate"] < -.05 or d["fall_rate"] > .02
                 or d["gentle_goal_rate"] < -.05 or d["first_forward_mps"] < -.05]
    improved = [n for n, d in deltas.items() if n >= 24 and d.get("paired_wins", 0) >= 2
                and d["events_per_episode_reduction"] >= .10 and d["mean_peak_n_reduction"] >= .05
                and d.get("wheel_hard_rate", 1) <= 0]
    if regressed:
        return f"review: regression at {regressed}"
    if through >= 1800 and len(improved) < 2:
        return "review: no consistent reduction of collisions and force at 24/48/80"
    return "pass"


def run_trial(trial, uid, through, *, audit=False):
    info = read(trial / "manifest.json")
    code = trial / "code"
    require(git("-C", str(code), "rev-parse", "HEAD") == info["ref"]
            and not git("-C", str(code), "status", "--porcelain", "--untracked-files=no")
            and digest(code / "assets/t1.xml") == info["robot"], f"Code or robot changed in {code}")
    src, teacher = trial / "source.pt", trial / "teacher.pt"
    require(digest(src) == info["source"] and digest(teacher) == info["teacher"], "Snapshot changed")
    mesh = ["--robot-mesh-dir", info["mesh"]] if info["mesh"] else []
    train = trial / "train"
    result = trial / f"report-{through}.json"
    require(not result.exists(), f"Already checked {result}")
    previous = {1800: 300, 50000: 1800}.get(through)
    if previous:
        checked = read(trial / f"report-{previous}.json")
        require(checked["verdict"] == "pass", f"{trial.name}: {checked['verdict']}")
    if not (train / "latest.pt").exists():
        require(through == 300 and not train.exists(), "Use a new empty run directory")
        launch = ["mix-i", src, "--teacher", teacher, "--teacher-iteration", 22408, "--teacher-toys", 80,
                  "--out", train]
    else:
        import torch
        last = train / "latest.pt"
        checkpoint = torch.load(last, weights_only=True, map_location="cpu")
        step = checkpoint["iteration"]
        require(step in (through, previous) and checkpoint["config"]["initial_student"]["sha256"] == info["source"]
                and checkpoint["config"]["ppo_reward"] == "impact_v3", f"Unexpected checkpoint at {last}")
        if step == previous:
            require(digest(last) == checked["checkpoint"], f"Checkpoint changed after the last evaluation: {last}")
        del checkpoint
        launch = [] if step == through else ["resume", "--resume", last,
                                             "--preset", "trot-precision-sync", "--fast-distill"]
    require(not (audit and launch), "audit requires a completed pilot checkpoint")
    if launch:
        command(trial, uid, f"train-{through}", [*launch, *COMMON, "--stop-after", through, *mesh])
    health = check_run(train, through)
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
    write(result, dict(health=health, delta=delta, verdict=decision, checkpoint=digest(train / "latest.pt")))
    print(trial.name, decision, result, flush=True)
    return decision == "pass"


def run_group(gpu, keys, out, through, audit):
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
                    success = run_trial(trial, uid, through, audit=audit) and success
            except Exception as exc:
                print(f"{key} GPU {gpu}: {exc}", file=sys.stderr, flush=True)
                success = False
    return success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "pilot", "audit", "handoff", "train"))
    parser.add_argument("--jobs", required=True, help="1:HW,3:F,4:E,5:H,7:RF,6:I or 0:M. Reuse an index to queue.")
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
    through = dict(pilot=300, audit=300, handoff=1800, train=50000)[args.action]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(groups)) as pool:
        futures = {pool.submit(run_group, gpu, keys, args.out, through, args.action == "audit"): gpu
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
