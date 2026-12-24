"""Matched perception pretraining trials on explicitly assigned, idle GPUs."""
import argparse
from collections import deque
from contextlib import ExitStack
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time

from .distill import digest
from .distill_holdout import LANES, LAYOUTS
from .distill_pair import child, gpu_info

CHECKS = (800, 2000)
DENSITIES = (4, 12, 24, 64)
SEED = 780001


def options(argv=None):
    parser = argparse.ArgumentParser(prog="bash distill.sh bcd", description=__doc__)
    parser.add_argument("--toy-root", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--robot-mesh-dir", type=Path, default=os.environ.get("T1_MESH_DIR"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", required=True, help="Allowed physical nvidia-smi indices")
    parser.add_argument("--variants", choices=list("BCDH"), nargs="+", default=["B", "D", "C"])
    parser.add_argument("--arms", choices=("both", "warm", "joint"), default="both")
    parser.add_argument("--num-envs", type=int, choices=(1024, 1536, 2048), default=2048)
    parser.add_argument("--batch-envs", type=int, choices=(32, 64), default=64)
    parser.add_argument("--seed", type=int, default=31517)
    parser.add_argument("--stop-after", type=int, choices=CHECKS, default=2000)
    parser.add_argument("--start", action="store_true", help="Run after preflight. Otherwise only print the plan")
    args = parser.parse_args(argv)
    if (len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0 or
            len(set(args.variants)) != len(args.variants) or not 0 <= args.seed < SEED - 2000):
        parser.error("Use unique cards and variants, and a training seed outside the holdout range")
    if args.out.exists() or args.out.is_symlink():
        parser.error("Use a new output directory. Existing experiments are never overwritten")
    args.out = args.out.absolute()
    args.toy_root = args.toy_root.resolve(strict=True)
    args.teacher = args.teacher.resolve(strict=True)
    args.sha = digest(args.teacher)
    if args.robot_mesh_dir:
        args.robot_mesh_dir = args.robot_mesh_dir.resolve(strict=True)
        from .distill import _vision_geometry
        args.sync_read = True
        _vision_geometry(args)
    return args


def trials(args):
    arms = ("warm", "joint") if args.arms == "both" else (args.arms,)
    return [f"{v}-{a}" for a in arms for v in args.variants]


def commands(args, name):
    variant, arm = name.split("-")
    root = args.out / name
    base = ["bash", str(args.toy_root / "distill.sh")]
    mesh = ["--robot-mesh-dir", str(args.robot_mesh_dir)] if args.robot_mesh_dir else []
    opts = ["--variant", variant, "--perception-warmup" if arm == "warm" else "--no-perception-warmup",
            "--teacher", str(args.teacher), "--teacher-sha256", args.sha, "--teacher-iteration", "22408",
            "--teacher-toys", "80", "--seed", str(args.seed), "--num-envs", str(args.num_envs),
            "--steps", "128", "--batch-envs", str(args.batch_envs), "--layout-iters", "25",
            "--until", "50000", "--stop-after", str(args.stop_after), "--profile-every", "25",
            "--out", str(root)]
    if not importlib.util.find_spec("tensorboard"):
        opts.append("--no-tensorboard")
    yield "train", base + ["fresh", *opts, *mesh]
    # Only after a completed job, use frozen students without a teacher or optimizer.
    for step in CHECKS:
        if step > args.stop_after:
            continue
        for toys in DENSITIES:
            folder = root / "validation" / str(step) / str(toys)
            yield f"eval-{step}-{toys}", base + [
                "eval", str(root / f"probe-{step:06}.pt"), "--eval-full-dr", "--num-envs", str(LANES),
                "--layouts", str(LAYOUTS), "--toys", str(toys), "--seed", str(SEED),
                "--no-tensorboard", "--out", str(folder), *mesh]


def check_gpu(index, lanes):
    gpu = gpu_info(index)
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None and not {str(index), gpu["uuid"]}.intersection(mask.split(",")):
        raise RuntimeError("GPU is outside CUDA_VISIBLE_DEVICES")
    minimum = {1024: 12288, 1536: 16384, 2048: 20480}[lanes]
    if gpu["free_mib"] < minimum:
        raise RuntimeError(f"Only {gpu['free_mib']} MiB free, need {minimum} MiB for preflight")
    return gpu


def acquire(args, stack, limit):
    cards = []
    for index in args.gpus:
        if len(cards) >= limit:
            break
        try:
            gpu = check_gpu(index, args.num_envs)
            if args.start:
                # Share the lease with the existing A/B launcher.
                path = Path(tempfile.gettempdir()) / f"toy-fmn-pair-{gpu['uuid']}.lock"
                fd = os.open(path, os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW, 0o644)
                lease = stack.enter_context(os.fdopen(fd, "rb"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, RuntimeError, subprocess.CalledProcessError, ValueError) as exc:
            print(f"Skip GPU {index}: {exc}", file=sys.stderr, flush=True)
            continue
        cards.append(gpu)
    if not cards:
        raise RuntimeError("No assigned GPU is available. No jobs started")
    return cards


def run(args, cards, names):
    """A training process lives across all layouts. Failed jobs never restart."""
    pending, free, running, failed = deque(names), deque(cards), {}, []
    with ExitStack() as stack:
        while pending or running:
            while pending and free:
                gpu = free.popleft()
                name = pending.popleft()
                running[name] = [gpu, iter(commands(args, name)), None]
            for name, (gpu, stream, proc) in list(running.items()):
                if proc is not None and proc.poll() is None:
                    continue
                if proc is not None and proc.returncode:
                    failed.append(name)
                    print(f"{name} exit={proc.returncode}. No restart. See {args.out}/{name}.*.log", flush=True)
                else:
                    task = next(stream, None)
                    if task is not None:
                        phase, cmd = task
                        log = args.out / f"{name}.{phase}.log"
                        try:
                            current = check_gpu(gpu["index"], args.num_envs)
                            if current["uuid"] != gpu["uuid"]:
                                raise RuntimeError("Physical GPU changed")
                            env = dict(os.environ, PY=sys.executable, CUDA_VISIBLE_DEVICES=gpu["uuid"])
                            job = stack.enter_context(child(cmd, log, env=env))
                        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
                            print(f"GPU {gpu['index']} disabled: {name} {phase} {exc}", flush=True)
                            if proc is None:
                                pending.appendleft(name)
                            else:
                                failed.append(name)
                            del running[name]
                            continue
                        running[name][2] = job
                        print(f"GPU {gpu['index']} {name} {phase} pid={job.pid} log={log}", flush=True)
                        continue
                    print(f"{name} validation finished", flush=True)
                del running[name]
                free.append(gpu)
            if not running and not free:
                failed.extend(pending)
                break
            if running:
                time.sleep(2)
    return failed


def main(argv=None):
    args = options(argv)
    if not (args.toy_root / "assets/t1.xml").is_file():
        raise FileNotFoundError("Prepare the private assets/t1.xml in this checkout")
    names = trials(args)
    with ExitStack() as stack:
        cards = acquire(args, stack, len(names))
        plan = dict(cards=cards, trials=names, teacher_sha256=args.sha, stop_after=args.stop_after,
                    seed=args.seed, num_envs=args.num_envs, robot_sha256=digest(args.toy_root / "assets/t1.xml"),
                    commands={name: dict(commands(args, name)) for name in names})
        print(f"Idle GPUs {[g['index'] for g in cards]}. Queue {names}", flush=True)
        print("Each job trains once, then validates frozen checkpoints. "
              "Validation and the next arm use separate processes.", flush=True)
        for name in names:
            print(shlex.join(plan["commands"][name]["train"]), flush=True)
        if not args.start:
            return
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        failed = run(args, cards, names)
        from .distill_bcd_report import write_report
        issues = write_report(args.out, plan)
        if failed:
            raise SystemExit(f"Incomplete trials: {failed}. Check individual logs. No automatic retries.")
        if issues:
            raise SystemExit("Validation incomplete. No unverified comparison was scored.")


if __name__ == "__main__":
    main()
