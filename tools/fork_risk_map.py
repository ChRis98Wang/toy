"""Fork a trusted, paused joint student into a new anchored-map resume directory."""
import argparse
import hashlib
from pathlib import Path
import shlex
import sys
import tempfile
from types import SimpleNamespace

if __package__:
    from .mix_i_batch import ROOT, digest, pin, require, write
else:
    from mix_i_batch import ROOT, digest, pin, require, write


def fork(source, out, mesh=None, batch_envs=32):
    """Keep Adam, schedules and both randomization profiles. Change map semantics only."""
    import torch
    from forget_me_not.t1 import distill, risk_field
    from forget_me_not.t1.distill_policy import JointStudent
    from forget_me_not.t1.mix_i import MixI, VERSION

    source = source.expanduser().resolve(strict=True)
    out = out.expanduser().resolve()
    require(source.name == "latest.pt" and not out.is_relative_to(source.parent),
            "Use the run's latest.pt and a new directory outside that run")
    require(not out.exists() and batch_envs > 0, "Choose a new directory and positive replay batch")
    # Pin one open inode even if a trainer atomically replaces the file.
    with source.open("rb") as f:
        fingerprint = hashlib.file_digest(f, "sha256").hexdigest()
        f.seek(0)
        ck = torch.load(f, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    require(cfg.get("mix_i") == VERSION and cfg.get("field_rank") == "swept_v1"
            and cfg.get("risk_field_mode") == "future" and cfg.get("mixed_variant") in ("E", "F")
            and cfg.get("risk_map_mode", "legacy") == "legacy" and cfg.get("preset") == distill.SYNC_PRESET
            and cfg.get("dr_profile") == "deploy" and cfg.get("vision_dr") == "v25" and cfg.get("ppo")
            and ck.get("precision_distill") and ck.get("optimizer") and ck.get("auxiliary")
            and ck.get("steps_collected") and ck.get("mix_g"), "Need a complete legacy E/I joint latest.pt")
    end = cfg["mixed_schedule"]["end"]
    schedule = MixI(cfg["seed"], cfg["layout_iters"], end, ck["mix_g"])
    require(0 < ck["iteration"] == schedule.iteration < end and not schedule.iteration % schedule.layout_iters,
            "Pause at a layout boundary with training budget left")
    require(digest(ROOT / "assets/t1.xml") == cfg["robot_sha256"], "Robot XML differs from training")
    mesh = mesh.expanduser().resolve(strict=True) if mesh else None
    distill._vision_geometry(SimpleNamespace(sync_read=True, robot_mesh_dir=mesh), cfg)
    JointStudent.from_payload(ck)
    ck["config"] = dict(cfg, risk_field=risk_field.VERSION, risk_map_mode="anchored")

    cmd = ["bash", "distill.sh", "resume", "--resume", str(out / "latest.pt"),
           "--preset", cfg["preset"], "--fast-distill", "--batch-envs", str(batch_envs)]
    for key in ("num_envs", "steps", "seed", "layout_iters"):
        cmd.extend(["--" + key.replace("_", "-"), str(cfg[key])])
    if mesh:
        cmd.extend(["--robot-mesh-dir", str(mesh)])
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".map-fork-", dir=out.parent) as d:
        stage = Path(d)
        teacher = stage / "frozen_teacher.pt"
        pin(source.with_name(teacher.name), teacher)
        require(digest(teacher) == cfg["teacher_sha256"], "Frozen teacher differs from training")
        torch.save(ck, stage / "latest.pt")
        model, saved = distill.read_student(stage / "latest.pt")
        require(model.risk_field.map_mode == "anchored", "Use a checkout with the anchored map")
        # Strictly reload the saved auxiliary and Adam groups on CPU, without a simulator.
        opts = SimpleNamespace(device="cpu", lr=cfg["lr"],
                               **{k: cfg.get(k, 0.) for k in distill.DEFAULT_AUX})
        distill._training_modules(model, opts, SimpleNamespace(risk_mix=0.), saved)
        write(stage / "provenance.json", dict(iteration=schedule.iteration, source_sha256=fingerprint,
              fork_sha256=saved["sha256"], teacher_sha256=cfg["teacher_sha256"], robot_sha256=cfg["robot_sha256"],
              risk_map_mode="anchored", resume=shlex.join(cmd)))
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
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT / "student"), str(ROOT)]
    print(shlex.join(fork(args.source, args.out, args.robot_mesh_dir, args.batch_envs)))


if __name__ == "__main__":
    main()
