"""Plan fresh K students, paired V4 controls or single/synchronized V5. Only --run starts processes."""
import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "student"), str(root)]

from forget_me_not.t1.distill_protocol import K_INPUTS, K_SIX
from tools import mix_i_batch as batch

ROOT = batch.ROOT
# These arms change training gradients only. They intentionally share Full's
# sensor inputs, actor width, risk decoders and deployment state dict.
GRADIENT_ARMS = ("isolated", "partial")


def gpu_list(value):
    ids = [item.strip() for item in value.split(",")]
    if (len(ids) > len(K_SIX) or not all(item.isdecimal() for item in ids)
            or len(set(map(int, ids))) != len(ids)):
        raise argparse.ArgumentTypeError("Specify one to six distinct, non-negative GPU indices")
    return list(map(int, ids))


def variant_list(value):
    variants = tuple(item.strip() for item in value.split(","))
    if (len(variants) > len(K_SIX) or len(set(variants)) != len(variants)
            or any(mode not in K_INPUTS + GRADIENT_ARMS for mode in variants)):
        raise argparse.ArgumentTypeError("Choose one to six distinct modes from " + ", ".join(K_INPUTS + GRADIENT_ARMS))
    return variants


def plan(args):
    """Reuse the trainer's CLI and CPU teacher validation before reserving any devices."""
    from forget_me_not.t1 import distill
    from forget_me_not.t1.distill_teacher import load_teacher

    if not getattr(args, "motion_k", False) and any(v in GRADIENT_ARMS for v in args.variants):
        raise ValueError("isolated and partial require --motion-k")
    out = args.out.expanduser()
    batch.require(not out.is_symlink() and not out.exists(), f"Choose a new output: {out}")
    out = out.resolve()
    distill.resolve_toy(ROOT)
    source = args.teacher.expanduser().resolve(strict=True)
    teacher = load_teacher(source)
    v4 = getattr(args, "v4", None)
    v5 = getattr(args, "v5", False)
    if v4 or v5:
        from forget_me_not.t1.distill_teacher import require_v2_5000
        require_v2_5000(teacher)
    if args.teacher_sha256 is not None:
        batch.require(teacher.sha256 == args.teacher_sha256,
                      "Teacher SHA256 differs from the reference evaluation")
    mesh = args.robot_mesh_dir.expanduser().resolve(strict=True) if args.robot_mesh_dir else None
    geometry = distill._vision_geometry(SimpleNamespace(sync_read=True, robot_mesh_dir=mesh))
    jobs = []
    sync = getattr(args, "trajectory_risk", False) and len(args.gpus) > 1 and v4 != "paired"
    # V5 keeps V4's normal attention path. Only V4 paired launches two students.
    version = dict(v4_mode=v4) if v4 else {}
    if v5:
        from forget_me_not.t1.foot_rank import VERSION
        version.update(v5_foot_rank=VERSION, v5_mode="sync" if sync else "single")
    labels = args.variants
    if version:
        labels = ("off", "normal") if v4 == "paired" else ("normal",)
    for label, gpu in zip(labels, args.gpus[:1] if sync else args.gpus, strict=True):
        variant = "full" if version else label
        grad_mode = variant if variant in GRADIENT_ARMS else "shared"
        if getattr(args, "trajectory_risk", False):
            if variant != "full":
                raise ValueError("Trajectory Risk has one variant: full")
            grad_mode = "isolated"
        inputs = "full" if variant in GRADIENT_ARMS else variant
        flags = ["--toy-root", str(ROOT), "--device", "cuda:0", "--fresh-k", inputs,
                 "--teacher", str(out / "teacher.pt"), "--teacher-sha256", teacher.sha256,
                 "--out", str(out / label / "train"), "--until", str(args.until),
                 "--num-envs", str(getattr(args, "num_envs", 1024)), "--steps", "128", "--seed", str(args.seed)]
        if getattr(args, "motion_k", False):
            flags.extend(["--motion-k", "--risk-grad-mode", grad_mode])
        if sync:
            flags.extend(["--gpus", ",".join(map(str, args.gpus))])
        if version:
            flags.extend(["--v4-bias", label])
        if v5:
            flags.append("--v5-foot-rank")
        if getattr(args, "profile", "paper") == "compact":
            flags.extend(["--profile", "compact"])
        if getattr(args, "parallel_footholds", False):
            flags.append("--trajectory-risk" if getattr(args, "trajectory_risk", False) else "--parallel-footholds")
        elif getattr(args, "action_risk_multistep", False):
            flags.append("--action-risk-multistep")
        elif getattr(args, "action_risk", False):
            flags.append("--action-risk")
        if getattr(args, "stable_k", False):
            flags.append("--stable-k")
        if args.early_warning:
            flags.append("--early-warning")
        if args.teacher_iteration is not None:
            flags.extend(["--teacher-iteration", str(args.teacher_iteration)])
        if getattr(args, "teacher_toys", None) is not None:
            flags.extend(["--teacher-toys", str(args.teacher_toys)])
        if mesh:
            flags.extend(["--robot-mesh-dir", str(mesh)])
        opts = distill.options(flags)
        distill._check_teacher(opts, teacher)
        batch.require(opts.preset == distill.SYNC_PRESET and opts.vision_dr == "v25"
                      and opts.progressive_dr and opts.layout_iters == 25
                      and not (opts.resume or opts.init_student or opts.ppo_from),
                      "K requires fresh students and the full deploy/V25 schedule")
        jobs.append(dict(gpu=gpu, variant=label, log=str(out / label / "train.log"),
                         argv=[sys.executable, "-m", "forget_me_not.t1.distill", *flags]))
        if version:
            jobs[-1].update(**version, v4_bias=label, profile=opts.profile, teacher_iteration=teacher.iteration)
        if sync:
            jobs[-1]["sync_gpus"] = args.gpus
        if sync or v5:
            jobs[-1].update(global_envs=opts.num_envs * len(args.gpus),
                            steps_per_iteration=opts.num_envs * opts.steps * len(args.gpus))
        if opts.motion_k:
            jobs[-1].update(k_inputs=inputs, risk_grad_mode=grad_mode)
        if opts.action_risk:
            jobs[-1]["action_risk"] = True
            if opts.action_risk_multistep:
                jobs[-1]["action_risk_multistep"] = True
        if opts.parallel_footholds:
            from forget_me_not.t1.landing_bank import PATH_VERSION, TRAJECTORY_VERSION
            jobs[-1]["parallel_footholds"] = TRAJECTORY_VERSION if opts.trajectory_risk else PATH_VERSION
    study = dict(out=str(out), teacher=str(source), teacher_sha256=teacher.sha256,
                 teacher_iteration=teacher.iteration, robot_sha256=batch.digest(ROOT / "assets/t1.xml"),
                 vision_geometry=geometry, seed=args.seed, until=args.until, jobs=jobs)
    if version:
        study.update(**version, teacher_trained_shapes=teacher.trained_toy_shapes,
                     student_shapes=teacher.toy_shapes, teacher_init_iteration=teacher.init_iteration)
    return study


def reserve(jobs, stack):
    """Share the GPU lock namespace with earlier Toy studies and refuse busy cards."""
    locks = Path(tempfile.gettempdir()) / f"toy-mix-i-{os.getuid()}"
    locks.mkdir(mode=0o700, exist_ok=True)
    handles = {}
    for job in jobs:
        gpu = job["gpu"]
        uid = batch.gpu_uuid(gpu)
        batch.require(uid.startswith("GPU-") and "/" not in uid and uid not in handles,
                      f"GPU {gpu} returned an invalid or duplicate physical UUID")
        handle = stack.enter_context((locks / uid).open("a"))
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"GPU {gpu} is reserved by another Toy run. No jobs started") from exc
        handles[uid] = handle
        job["gpu_uuid"] = uid
    return handles


def run(study):
    """Pin one teacher. The synchronized coordinator handles its own lifetime locks."""
    out = Path(study["out"])
    jobs = study["jobs"]
    sync = jobs[0].get("sync_gpus")
    cards = [dict(gpu=gpu) for gpu in sync] if sync else jobs
    with ExitStack() as stack:
        handles = reserve(cards, stack)
        out.mkdir(parents=True, exist_ok=False)
        snapshot = out / "teacher.pt"
        batch.pin(Path(study["teacher"]), snapshot)
        batch.require(batch.digest(snapshot) == study["teacher_sha256"], "Teacher changed during launch")
        batch.require(batch.digest(ROOT / "assets/t1.xml") == study["robot_sha256"], "Robot XML changed")
        for card in cards:
            gpu = card["gpu"]
            batch.require(batch.gpu_uuid(gpu) == card["gpu_uuid"], f"GPU {gpu} changed during launch")
        if sync:
            jobs[0]["gpu_uuids"] = [card["gpu_uuid"] for card in cards]
        pythonpath = os.pathsep.join(filter(None, (str(ROOT / "student"), str(ROOT), os.getenv("PYTHONPATH"))))
        env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONSAFEPATH="1", PYTHONUNBUFFERED="1",
                   PYTHONPATH=pythonpath)
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        batch.write(out / "manifest.json", study)
        for job in jobs:
            if sync:
                # Rechecked and reserved together by rl_parallel.launch before
                # spawning any worker. Keep the entire UUID allowlist visible.
                stack.close()
                visible, fds = ",".join(job["gpu_uuids"]), ()
            else:
                visible = job["gpu_uuid"]
                fds = (handles[visible].fileno(),)
            trial = out / job["variant"]
            trial.mkdir()
            with Path(job["log"]).open("x") as log:
                process = subprocess.Popen(job["argv"], cwd=ROOT, env=dict(env, CUDA_VISIBLE_DEVICES=visible),
                                           stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                           pass_fds=fds)
            job["pid"] = process.pid
            batch.write(trial / "manifest.json", {**job, "teacher_sha256": study["teacher_sha256"]})
            batch.write(out / "manifest.json", study)
            print(f"GPU {sync or job['gpu']} {job['variant']} PID {process.pid} -> {job['log']}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True, type=Path, help="Trusted frozen Trot teacher")
    parser.add_argument("--teacher-iteration", type=int, help="Require this frozen teacher iteration")
    parser.add_argument("--teacher-toys", type=int, help="Check the toy count in the frozen teacher checkpoint")
    parser.add_argument("--teacher-sha256", type=str.lower, help="Require the SHA256 from the teacher evaluation")
    parser.add_argument("--out", required=True, type=Path, help="New study directory")
    parser.add_argument("--gpus", type=gpu_list, required=True,
                        help="Physical indices. V3, V4 sync and V5 share one student. V4 paired runs off then normal.")
    route = parser.add_mutually_exclusive_group()
    route.add_argument("--v4", choices=("paired", "sync"),
                       help="Two GPUs with Teacher V2 #5000. Paired runs two students, sync runs one.")
    route.add_argument("--v5", action="store_true",
                       help="Teacher V2 #5000, per-foot ranking and V4 swing memory. One student on one or more GPUs.")
    parser.add_argument("--variants", type=variant_list, default=K_SIX,
                        help="Comma-separated K modes, one per GPU. Default: " + ",".join(K_SIX)
                             + ". Use --motion-k --variants full,isolated,partial for the gradient comparison.")
    parser.add_argument("--trajectory-risk", action="store_true",
                        help="Fresh K-Motion Full with ten distinct trajectory queries per leg")
    parser.add_argument("--profile", choices=("paper", "compact"), default="paper")
    parser.add_argument("--parallel-footholds", action="store_true",
                        help="Train a fine sole bank and conditional path risks with matched MJWarp trials")
    parser.add_argument("--action-risk-multistep", action="store_true",
                        help="Ten-tick per-leg action response instead of the single-command observer")
    parser.add_argument("--action-risk", action="store_true", help="Add a training-only action response model")
    parser.add_argument("--motion-k", action="store_true", help="K-Motion from scratch with guarded joint updates")
    parser.add_argument("--num-envs", type=int, default=1024, help="Parallel environments per GPU")
    parser.add_argument("--stable-k", action="store_true", help="Guard K joint updates and extend demonstrations")
    parser.add_argument("--early-warning", action="store_true", help="Enable early warning for each fresh K student")
    parser.add_argument("--until", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=31517)
    parser.add_argument("--robot-mesh-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Check inputs on CPU only (default)")
    mode.add_argument("--run", action="store_true", help="Check GPU availability and start selected jobs in background")
    args = parser.parse_args(argv)
    if args.v4 or args.v5:
        flag = "--v5" if args.v5 else "--v4"
        if args.v4 and len(args.gpus) != 2:
            parser.error("--v4 requires exactly two distinct physical GPU indices")
        if not (args.trajectory_risk and args.motion_k and args.profile == "compact" and args.variants == ("full",)):
            parser.error(f"{flag} requires --trajectory-risk --motion-k --profile compact --variants full")
        if args.teacher_iteration not in (None, 5000) or args.teacher_toys not in (None, 96):
            parser.error(f"{flag} requires Teacher V2 #5000 trained with 96 toys")
        args.teacher_iteration, args.teacher_toys = 5000, 96
    if args.trajectory_risk:
        if args.variants != ("full",):
            parser.error("--trajectory-risk requires --variants full for one shared student")
        if args.action_risk_multistep:
            parser.error("--trajectory-risk already trains a conditional risk model")
        args.parallel_footholds = True
    if args.parallel_footholds:
        if not args.motion_k or args.action_risk:
            parser.error("--parallel-footholds requires fresh K-Motion Full without --action-risk")
        # Also accept the old launch spelling, but use one path predictor.
        args.action_risk_multistep = False
    if args.action_risk_multistep and (not args.motion_k or args.action_risk):
        parser.error("--action-risk-multistep requires --motion-k without --action-risk")
    if args.action_risk and not args.motion_k:
        parser.error("--action-risk requires --motion-k")
    if not args.motion_k and any(v in GRADIENT_ARMS for v in args.variants):
        parser.error("isolated and partial require --motion-k")
    if args.num_envs < 3:
        parser.error("Need at least three environments per process")
    if not args.trajectory_risk and len(args.variants) != len(args.gpus):
        parser.error("Provide exactly one --gpus index per variant, in the same order")
    if args.until <= 0 or args.until % 25:
        parser.error("--until must end on a complete 25-iteration layout")
    try:
        study = plan(args)
        print(f"Frozen teacher #{study['teacher_iteration']} {study['teacher_sha256']} · "
              f"fresh students · seed {args.seed} · through {args.until}"
              + (" · K-Motion, performance-gated curriculum" if args.motion_k else
                 " · stable K, clean early warning" if args.stable_k else
                 " · early warning enabled" if args.early_warning else ""))
        if args.v4 or args.v5:
            title = f"V5 {study['v5_mode']} per-foot rank" if args.v5 else f"V4 {args.v4}"
            print(f"{title} · Teacher V2 from #{study['teacher_init_iteration']} "
                  f"({study['teacher_trained_shapes']}) · student layouts {study['student_shapes']}")
        for job in study["jobs"]:
            if "sync_gpus" in job:
                version = "V4 normal" if args.v4 else ("V5" if args.v5 else "V3")
                print(f"GPU {job['sync_gpus']} · one synchronized {args.profile} {version} student · "
                      f"{args.num_envs} envs/GPU · {job['global_envs']} global envs · "
                      f"{job['steps_per_iteration']} steps/iteration -> {job['log']}")
            elif args.v5:
                print(f"GPU {job['gpu']} · one compact V5 student · {job['global_envs']} envs · "
                      f"{job['steps_per_iteration']} steps/iteration -> {job['log']}")
            elif args.v4:
                print(f"GPU {job['gpu']} · independent {args.profile} V4 {job['v4_bias']} · "
                      f"{args.num_envs} envs -> {job['log']}")
            else:
                print(f"GPU {job['gpu']} {job['variant']} -> {job['log']}")
        if args.run:
            run(study)
        else:
            print("CPU plan only. Use --run to check GPUs and launch.")
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
