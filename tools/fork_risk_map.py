"""Fork a paused joint student for a map, action or fading imitation trial."""
import argparse
import hashlib
import os
from pathlib import Path
import shlex
import sys
import tempfile
from types import SimpleNamespace

if __package__:
    from .mix_i_batch import ROOT, digest, pin, require, write
else:
    from mix_i_batch import ROOT, digest, pin, require, write

MODES = ("legacy", "anchored", "anchored-no-rank")


def fork(source, out, mesh=None, batch_envs=32, *, map_mode=None, extra_iters=None, source_sha256=None,
         single_lock=False, fade_distill=False, spatial_actor=False):
    """Keep Adam, schedules and both randomization profiles. Explicitly pin the training treatment."""
    import torch
    from forget_me_not.t1 import distill, distill_fade, risk_field
    from forget_me_not.t1.distill_protocol import SINGLE_LOCK, migrate_single_lock
    from forget_me_not.t1.distill_policy import JointStudent
    from forget_me_not.t1.mix_i import MixI, VERSION

    source = source.expanduser().resolve(strict=True)
    out = out.expanduser().resolve()
    require(map_mode is None or map_mode in MODES, "Unknown map mode")
    require(source.name == "latest.pt" and not out.is_relative_to(source.parent),
            "Use the run's latest.pt and a new directory outside that run")
    require(not out.exists() and batch_envs > 0, "Choose a new directory and positive replay batch")
    # Pin one open inode even if a trainer atomically replaces the file.
    with source.open("rb") as f:
        fingerprint = hashlib.file_digest(f, "sha256").hexdigest()
        require(source_sha256 is None or source_sha256.lower() == fingerprint,
                "Source SHA256 mismatch. Use the expected paused latest.pt")
        f.seek(0)
        ck = torch.load(f, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    source_map = cfg.get("risk_map_mode", "legacy")
    rank = cfg.get("field_rank")
    require(source_map in ("legacy", "anchored") and
            (rank == "swept_v1" or (source_map == "anchored" and rank == "off")),
            "Expected a swept legacy or a recognized anchored map")
    source_mode = "anchored-no-rank" if rank == "off" else source_map
    if spatial_actor:
        require(not (single_lock or fade_distill or map_mode) and source_mode == "legacy",
                "Mix K starts from original Mix I. Its map, action and fade are fixed")
        map_mode = "anchored-no-rank"
    if map_mode is None:
        map_mode = source_mode if single_lock else "anchored"
    locked = cfg.get("action_profile") == SINGLE_LOCK
    fading = "fade_distill" in cfg
    if fading:
        distill_fade.validate(cfg)
        require(fade_distill and source_sha256 and source_mode == map_mode,
                "Preserve the fade treatment and pin the source on continuation")
    if locked:
        require(single_lock and source_sha256, "Pin the Single-Lock continuation or use a conditioned Mix I")
    if single_lock:
        require(locked or cfg.get("action_profile") == "conditioned",
                "--single-lock requires an original conditioned Mix I")
        require(map_mode == source_mode, "--single-lock must keep the source map and sweep scoring")
    require(source_mode == "legacy" or (source_mode == map_mode and source_sha256 is not None),
            "Start from a legacy checkpoint or pin the matching continuation with --source-sha256")
    require(cfg.get("mix_i") == VERSION
            and cfg.get("risk_field_mode") == "future" and cfg.get("mixed_variant") in ("E", "F")
            and cfg.get("preset") == distill.SYNC_PRESET
            and cfg.get("dr_profile") == "deploy" and cfg.get("vision_dr") == "v25" and cfg.get("ppo")
            and ck.get("precision_distill") and ck.get("optimizer") and ck.get("auxiliary")
            and ck.get("steps_collected") and ck.get("mix_g"), "Need a complete E/I joint latest.pt")
    end = cfg["mixed_schedule"]["end"]
    schedule = MixI(cfg["seed"], cfg["layout_iters"], end, ck["mix_g"])
    require(0 < ck["iteration"] == schedule.iteration < end and not schedule.iteration % schedule.layout_iters,
            "Pause at a layout boundary with training budget left")
    stop_after = None
    if extra_iters is not None:
        require(type(extra_iters) is int and extra_iters > 0, "Expected positive --extra-iters")
        stop_after = schedule.iteration + extra_iters
        require(stop_after <= end, "Requested extension exceeds the original training budget")
        require(stop_after % schedule.layout_iters == 0,
                f"Stop at a layout boundary. Use a multiple of {schedule.layout_iters} for --extra-iters")
    require(digest(ROOT / "assets/t1.xml") == cfg["robot_sha256"], "Robot XML differs from training")
    mesh = mesh.expanduser().resolve(strict=True) if mesh else None
    distill._vision_geometry(SimpleNamespace(sync_read=True, robot_mesh_dir=mesh), cfg)
    source_model = JointStudent.from_payload(ck)
    target_map = "legacy" if map_mode == "legacy" else "anchored"
    target_rank = "off" if map_mode == "anchored-no-rank" else "swept_v1"
    if spatial_actor:
        from tools.spatial_fork import migrate
        migrate(ck, source_model)
    elif single_lock and not locked:
        migrate_single_lock(ck)
    elif source_mode != map_mode:
        ck["config"] = dict(cfg, risk_field=risk_field.VERSION, risk_map_mode=target_map, field_rank=target_rank)
        if target_rank == "off":
            # SweptRisk has no learned weights. Only its fixed wheel geometry
            # buffer belongs to the removed module. Keep every field projection.
            del ck["student"]["risk_field.sweep.offsets"]

    del source_model
    if fade_distill:
        ck["config"]["fade_distill"] = distill_fade.VERSION
        distill_fade.validate(ck["config"])

    flags = ["--preset", cfg["preset"], "--fast-distill", "--batch-envs", str(batch_envs),
             "--until", str(end), "--vision-dr", cfg["vision_dr"], "--teacher-sha256", cfg["teacher_sha256"]]
    for key in ("num_envs", "steps", "seed", "layout_iters"):
        flags.extend(["--" + key.replace("_", "-"), str(cfg[key])])
    if stop_after is not None:
        flags.extend(["--stop-after", str(stop_after)])
    if mesh:
        flags.extend(["--robot-mesh-dir", str(mesh)])
    cmd = ["bash", "distill.sh", "resume", "--resume", str(out / "latest.pt"), *flags]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".map-fork-", dir=out.parent) as d:
        stage = Path(d)
        teacher = stage / "frozen_teacher.pt"
        pin(source.with_name(teacher.name), teacher)
        require(digest(teacher) == cfg["teacher_sha256"], "Frozen teacher differs from training")
        latest = stage / "latest.pt"
        if source_mode == map_mode and single_lock == locked and fade_distill == fading:
            pin(source, latest)
            require(digest(latest) == fingerprint, "Source changed while preparing the continuation")
        else:
            torch.save(ck, latest)
        model, saved = distill.read_student(latest)
        require(model.risk_field.map_mode == target_map
                and (model.risk_field.sweep is not None) == (target_rank == "swept_v1"),
                "Forked map or scoring mode differs from the request")
        if single_lock:
            require(model.action_profile == SINGLE_LOCK and not model.foot_memory.action_enabled
                    and not model.future_risk.enabled and model.candidates.use_risk and not model.candidates.ablate,
                    "Forked single-lock policy did not restore its action contract")
        if spatial_actor:
            require(model.spatial_actor is not None and model.candidates is None
                    and not model.foot_memory.action_enabled and not model.future_risk.enabled,
                    "Unexpected correction or point path in K")
        opts = distill.options(["--toy-root", str(ROOT), "--resume", str(latest), *flags])
        distill._adaptive_schedule(opts, saved, model)
        objective, _ = distill._objectives(opts, saved["config"])
        expected = distill_fade.SPATIAL_VERSION if spatial_actor else distill_fade.VERSION if fade_distill else None
        require(objective.get("fade_distill") == expected,
                "Forked training objective differs from the request")
        distill._aux_config(opts, saved["config"])
        # Strictly reload the saved auxiliary and Adam groups on CPU, without a simulator.
        opts.device = "cpu"
        distill._training_modules(model, opts, SimpleNamespace(risk_mix=0.), saved)
        write(stage / "provenance.json", dict(iteration=schedule.iteration, source_sha256=fingerprint,
              fork_sha256=saved["sha256"], teacher_sha256=cfg["teacher_sha256"], robot_sha256=cfg["robot_sha256"],
              source_mode=source_mode, risk_map_mode=map_mode, field_rank=target_rank,
              source_action_profile=cfg.get("action_profile"), action_profile=saved["config"].get("action_profile"),
              **({"fade_distill": expected} if expected else {}),
              until=end, layout_iters=schedule.layout_iters,
              extra_iters=extra_iters, stop_after=stop_after, resume=shlex.join(cmd)))
        out.mkdir(exist_ok=False)
        for name in ("frozen_teacher.pt", "provenance.json", "latest.pt"):
            (stage / name).rename(out / name)
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Trusted original E/I latest.pt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--robot-mesh-dir", type=Path)
    parser.add_argument("--batch-envs", type=int, default=32)
    parser.add_argument("--map-mode", choices=MODES, help="Defaults to anchored, or the source map for --single-lock")
    parser.add_argument("--spatial-actor", action="store_true",
                        help="Fork the original #1800 I into K with a single risk-conditioned motor head")
    parser.add_argument("--single-lock", action="store_true", help="Fork conditioned Mix I with one locked point per swing")
    parser.add_argument("--fade-distill", action="store_true",
                        help="Use student landing targets and taper teacher losses on Single-Lock or I-Anchored")
    parser.add_argument("--extra-iters", type=int, help="Pause after this many additional iterations, in whole layouts")
    parser.add_argument("--source-sha256", help="Pin the exact source latest.pt. Required for anchored continuations")
    parser.add_argument("--run", action="store_true", help="Execute a bounded single-lock, fade or spatial-actor trial after verification")
    args = parser.parse_args()
    if args.run and not ((args.single_lock or args.fade_distill or args.spatial_actor) and args.extra_iters):
        parser.error("--run requires --single-lock, --fade-distill or --spatial-actor and a positive --extra-iters")
    sys.path[:0] = [str(ROOT / "student"), str(ROOT)]
    cmd = fork(args.source, args.out, args.robot_mesh_dir, args.batch_envs, map_mode=args.map_mode,
               extra_iters=args.extra_iters, source_sha256=args.source_sha256, single_lock=args.single_lock,
               fade_distill=args.fade_distill, spatial_actor=args.spatial_actor)
    print(shlex.join(cmd), flush=True)
    if args.run:
        cmd[1] = str(ROOT / "distill.sh")
        os.execvpe(cmd[0], cmd, dict(os.environ, PY=sys.executable))


if __name__ == "__main__":
    main()
