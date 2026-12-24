# Toy Trot mixed distillation, adapted from ChRis98Wang/forget-me-not eac8f39.
"""Fork a Trot student with action conditioning on its own predicted foot placements."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import tempfile


def _arguments(argv, *, mixed=False):
    name = "mixed" if mixed else "plan"
    description = ("Fork a baseline Trot student for mixed layouts, staged deploy DR and teacher hand-off. "
                   "Branch A keeps the original actor. Branch B adds plan-conditioned actions.") if mixed else __doc__
    p = argparse.ArgumentParser(prog="bash distill.sh" if mixed else f"./t1.sh lab toys-distill-{name}", description=description)
    p.add_argument("--toy-root", type=Path, required=True)
    p.add_argument("--from-run", type=Path, required=True, help="Read-only Trot run with latest.pt and frozen_teacher.pt")
    p.add_argument("--out", type=Path, required=True,
                   help="New directory for this branch's variant" if mixed else "New experiment B directory")
    p.add_argument("--control-out", type=Path,
                   help="B only. Also prepare A from exactly the same snapshot. Launch A separately")
    p.add_argument("--until", type=int, default=10000, help="Total iterations including the source checkpoint")
    p.add_argument("--robot-mesh-dir", type=Path, help="Original T1 link meshes if used in the source")
    p.add_argument("--batch-envs", type=int, help="Replay chunk size, inherited from sizing.json or 64")
    p.add_argument("--teacher-graph", action=argparse.BooleanOptionalAction)
    p.add_argument("--fused-tof", action=argparse.BooleanOptionalAction)
    if mixed:
        p.set_defaults(plateau_assist=False, precision_distill=True)
    else:
        p.add_argument("--plateau-assist", action=argparse.BooleanOptionalAction, default=True)
        p.add_argument("--precision-distill", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--prepare-only", action="store_true", help="Prepare checkpoints and print commands without training")
    args = p.parse_args(argv)
    args.variant = "B"
    if mixed:
        from .distill_variant import VARIANT
        if VARIANT not in ("A", "B"):
            p.error("Only A/B fork an earlier student. Use bash distill.sh fresh for this variant")
        if VARIANT == "A" and args.control_out is not None:
            p.error("Branch A already prepares the control. Use --control-out only on B")
        args.variant = VARIANT
    args.from_run = args.from_run.resolve(strict=True)
    destinations = [args.out] + ([args.control_out] if args.control_out else [])
    used = [args.from_run]
    for path in destinations:
        resolved = path.resolve()
        if path.is_symlink() or path.exists() or any(
                resolved.is_relative_to(other) or other.is_relative_to(resolved) for other in used):
            p.error("Use new, separate output directories outside --from-run")
        used.append(resolved)
    return args


def _settings(args, cfg, *, mixed=False):
    """Recover performance switches and check the original robot and sensor geometry."""
    from .distill import _vision_geometry, digest
    if digest(args.toy_root / "assets/t1.xml") != cfg["robot_sha256"]:
        raise ValueError("Robot does not match source student")
    sizing = args.from_run / "sizing.json"
    if mixed and not sizing.is_file():
        # A previous plan experiment's control may not have a sizing report.
        sizing = args.from_run / "plan_fork.json"
    meta = json.loads(sizing.read_text()) if sizing.is_file() else {}
    opts = shlex.split(meta.get("resume", ""))  # Never execute stored commands.
    if args.batch_envs is None:
        args.batch_envs = meta.get("batch_envs", 64)
    if type(args.batch_envs) is not int or args.batch_envs < 1:
        raise ValueError("Expected positive --batch-envs")
    args.no_teacher_graph = not args.teacher_graph if args.teacher_graph is not None else "--no-teacher-graph" in opts
    args.no_fused_tof = not args.fused_tof if args.fused_tof is not None else "--no-fused-tof" in opts
    if args.plateau_assist and round(cfg["num_envs"] * cfg.get("demo_fraction", 0)) < 1:
        raise ValueError("This source has no demonstration lanes. Use --no-plateau-assist")
    args.sync_read = cfg.get("sync_read", False)
    if args.robot_mesh_dir is None and "--robot-mesh-dir" in opts:
        args.robot_mesh_dir = Path(opts[opts.index("--robot-mesh-dir") + 1])
    _vision_geometry(args, cfg)


def main(argv=None, *, mixed=False):
    args = _arguments(argv, mixed=mixed)
    from .distill import digest, save, upgrade_plan_checkpoint
    from .distill_scale import _command, _snapshot

    with tempfile.TemporaryDirectory(prefix="fmn-plan-") as scratch, ExitStack() as rollback:
        # Pin the bytes once. Even a concurrent replacement of latest.pt cannot split the pair.
        root = Path(scratch)
        original = root / "latest.pt"
        frozen = root / "teacher.pt"
        shutil.copyfile(args.from_run / "latest.pt", original)
        (root / "frozen_teacher.pt").symlink_to(args.from_run / "frozen_teacher.pt")
        ck = _snapshot(root, frozen)
        if args.until <= ck["iteration"]:
            raise ValueError("--until must exceed the source checkpoint iteration")
        cfg = ck["config"]
        _settings(args, cfg, mixed=mixed)
        if mixed:
            from .distill import mixed_checkpoint
            primary = mixed_checkpoint(ck, args.variant, args.until)
            control = mixed_checkpoint(ck, "A", args.until) if args.control_out else None
            manifest = "mixed_fork.json"
        else:
            primary, control = upgrade_plan_checkpoint(ck), ck
            manifest = "plan_fork.json"
        origin = dict(source=str(args.from_run), source_sha256=digest(original), iteration=ck["iteration"],
                      teacher_sha256=cfg["teacher_sha256"], batch_envs=args.batch_envs)
        jobs = []
        for directory, variant, payload in ((args.control_out, "A", control), (args.out, args.variant, primary)):
            if directory is None:
                continue
            # Reserve exclusively, including against a concurrent launch with identical arguments.
            directory.mkdir(parents=True, exist_ok=False)
            rollback.callback(directory.rmdir)
            for name in ("frozen_teacher.pt", "latest.pt.tmp", "latest.pt", manifest):
                rollback.callback((directory / name).unlink, missing_ok=True)
            shutil.copyfile(frozen, directory / "frozen_teacher.pt")
            if mixed or variant == "B":
                save(directory / "latest.pt", payload)
            else:
                shutil.copyfile(original, directory / "latest.pt")
            converted = payload["config"]
            options = _command(args, converted, directory, converted["num_envs"], args.until, probe=False)
            resume = shlex.join(["bash", "distill.sh", "resume", *options])
            record = dict(**origin, variant=variant, plan_action=variant == "B", resume=resume)
            if mixed:
                record["mixed_schedule"] = converted["mixed_schedule"]
            (directory / manifest).write_text(json.dumps(record, indent=2) + "\n")
            jobs.append((variant, resume))
        rollback.pop_all()
    for variant, command in jobs:
        print(f"Experiment {variant} from iteration {origin['iteration']}\n{command}", flush=True)
    if not args.prepare_only:
        # Only --out starts here. A separate --control-out needs its own GPU.
        os.execv(sys.executable, [sys.executable, "-m", "forget_me_not.t1.distill", *options])


if __name__ == "__main__":
    is_mixed = sys.argv[1:2] == ["mixed"]
    main(sys.argv[2:] if is_mixed else sys.argv[1:], mixed=is_mixed)
