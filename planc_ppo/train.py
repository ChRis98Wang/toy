"""Train a T1 PLANC teacher on Isaac Lab. See also distill and finetune."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import math
import os
from pathlib import Path
import subprocess
from time import perf_counter


def options(stage=None, argv=None):
    from .tasks import TASKS
    parser = argparse.ArgumentParser(description="T1 PLANC on Isaac Lab")
    parser.add_argument("--task", choices=[k for k, (s, _) in TASKS.items() if stage in (None, s)],
                        help="defaults to teacher PPO for the unified train entry point")
    parser.add_argument("--asset", type=Path, default=os.environ.get("T1_ASSET"),
                        help="local T1-V2 USD (or set T1_ASSET)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--iters", type=int, default=1, help="additional iterations")
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--out", required=True, type=Path, help="new run directory")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--layout-seed", type=int, default=2000)
    parser.add_argument("--toys", type=int, default=0)
    parser.add_argument("--unique", choices=("left", "right"), help="fixed FL stepping area at phase zero")
    parser.add_argument("--start-stop", action="store_true", help="ramp, brake, hold and resume in each episode")
    parser.add_argument("--speed", type=float, default=.2, help="forward command in m/s")
    parser.add_argument("--noise", type=float, help="default .01 for fine-tuning and 0 otherwise")
    parser.add_argument("--continue-on-contact", action="store_true")
    parser.add_argument("--profile", action="store_true", help="time environment components")
    parser.add_argument("--student", choices=["A", "B"])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path, help="latest.pt from this stage and view")
    source.add_argument("--teacher", type=Path, help="teacher latest.pt for distillation")
    source.add_argument("--init-from", type=Path, help="distilled student latest.pt for fine-tuning")
    args = parser.parse_args(argv)
    if args.task is None:
        pair = (stage or "teacher", args.student or "A")
        args.task = next((k for k, v in TASKS.items() if v == pair), None)
        if args.task is None:
            parser.error("unsupported stage/student combination")
    args.stage, student = TASKS[args.task]
    if args.student and args.student != student:
        parser.error("student view does not match --task")
    args.student = student
    if args.noise is None:
        args.noise = .01 if args.stage == "finetune" else 0.
    if not args.resume and (bool(args.teacher) != (args.stage == "distill") or
                            bool(args.init_from) != (args.stage == "finetune")):
        parser.error("new runs use --teacher for distillation and --init-from for fine-tuning only")
    if args.asset is None or not args.asset.is_file() or args.asset.suffix not in (".usd", ".usda", ".usdc"):
        parser.error("supply a local T1-V2 USD with --asset or T1_ASSET")
    if (min(args.num_envs, args.iters, args.save_every) <= 0 or min(args.toys, args.noise) < 0 or
            not math.isfinite(args.noise) or not math.isfinite(args.speed)):
        parser.error("expected positive counts and nonnegative --toys and --noise")
    if 301 <= args.layout_seed <= 320 or 401 <= args.layout_seed <= 450:
        parser.error("reserved evaluation layout seed")
    if args.unique and (args.toys or args.start_stop or args.speed != .2):
        parser.error("--unique uses a fixed layout and constant 0.20 m/s")
    start = args.teacher or args.init_from or args.resume
    if start is not None and not start.is_file():
        parser.error("missing input checkpoint")
    return args


def revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(stage=None):
    start = perf_counter()
    args = options(stage)
    try:
        engine = {p: version(p) for p in ("isaaclab", "newton", "mujoco-warp", "warp-lang")}
    except PackageNotFoundError as exc:
        raise SystemExit(f"Missing {exc.name}. Run in the Isaac Lab environment described in PLANC_PPO.md.")
    from . import rewards
    from .learning import fit
    from .tasks import make_env

    source = args.teacher or args.resume or args.init_from
    fingerprint = digest(args.asset)
    metadata = dict(task=args.task, commit=revision(), engine=engine, reward_cfg=rewards.CONFIG,
                    reward_sha256=digest(rewards.__file__),
                    source_sha256=digest(source) if source else None,
                    toys=args.toys, layout_seed=args.layout_seed, speed=args.speed, noise=args.noise,
                    unique=args.unique, start_stop=args.start_stop,
                    continue_on_contact=args.continue_on_contact, iters=args.iters, profile=args.profile)
    env = make_env(asset=str(args.asset.resolve()), num_envs=args.num_envs, device=args.device,
                   seed=args.seed, toys=args.toys, layout_seed=args.layout_seed, speed=args.speed,
                   stage=args.stage, student=args.student, continue_on_contact=args.continue_on_contact,
                   noise=args.noise, unique=args.unique, phase=0. if args.unique else None)
    try:
        env.planc_runtime.start_stop = args.start_stop
        metadata["layout"] = env.layout
        metadata["startup_s"] = perf_counter() - start
        fit(env, stage=args.stage, out=args.out, iters=args.iters, seed=args.seed, student=args.student,
            teacher=args.teacher, init_from=args.init_from, resume=args.resume, profile=args.profile,
            asset_sha256=fingerprint, metadata=metadata, save_every=args.save_every)
    finally:
        env.close()


if __name__ == "__main__":
    main()
