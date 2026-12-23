"""FMN eac8f39 helpers selected for Toy Trot distillation only."""
import shutil


def _snapshot(source, frozen):
    """Read one atomic checkpoint, even if another trainer replaces latest.pt."""
    import torch
    from .distill import SYNC_PRESET, TASK, digest
    with (source / "latest.pt").open("rb") as f:
        checkpoint = torch.load(f, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    if (cfg["task"] != TASK or cfg.get("preset") not in ("trot-precision", SYNC_PRESET)
            or "ppo" in cfg or "optimizer" not in checkpoint or "course" not in checkpoint):
        raise ValueError("Expected a resumable precision Trot student, including optimizer and course")
    shutil.copyfile(source / "frozen_teacher.pt", frozen)
    if digest(frozen) != cfg["teacher_sha256"]:
        raise ValueError("Source teacher does not match student")
    return checkpoint


def _command(args, cfg, output, lanes, until, *, probe):
    opts = ["--toy-root", str(args.toy_root.resolve()), "--resume", str(output.resolve() / "latest.pt"),
            "--preset", cfg["preset"], "--fast-distill", "--num-envs", str(lanes),
            "--batch-envs", str(args.batch_envs), "--until", str(until),
            "--profile-every", "1" if probe else "25"]
    for key in ("seed", "steps", "layout_iters", "teacher_only_iters", "anneal_iters", "vision_dr"):
        opts.extend(("--" + key.replace("_", "-"), str(cfg[key])))
    if args.robot_mesh_dir:
        opts.extend(("--robot-mesh-dir", str(args.robot_mesh_dir.resolve())))
    if args.no_teacher_graph:
        opts.append("--no-teacher-graph")
    if args.no_fused_tof:
        opts.append("--no-fused-tof")
    for key in ("plateau_assist", "precision_distill"):
        value = getattr(args, key, None)
        if value is not None:
            opts.append(("--" if value else "--no-") + key.replace("_", "-"))
    if probe:
        opts.append("--no-tensorboard")
    return opts
