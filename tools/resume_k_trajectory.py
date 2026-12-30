"""Validate a V3/V4/V5 training snapshot, then resume in a new directory."""
import argparse
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "student"))

from forget_me_not.t1 import distill, rl_parallel
from forget_me_not.t1.landing_bank import TRAJECTORY_VERSION


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latest", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, help="Defaults to frozen_teacher.pt alongside latest.pt")
    parser.add_argument("--gpus", required=True, help="Physical GPU IDs, comma separated")
    parser.add_argument("--out", type=Path, required=True, help="Must not already exist")
    parser.add_argument("--robot-mesh-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Validate only (default)")
    mode.add_argument("--run", action="store_true", help="Copy both snapshots and start training")
    args = parser.parse_args(argv)
    source = args.latest.resolve(strict=True)
    out = args.out.resolve()
    if out.exists() or source.name != "latest.pt":
        parser.error("Use a full latest.pt and a new output directory")
    devices = rl_parallel.devices(args.gpus)
    _, ck = distill.read_student(source)
    cfg = ck["config"]
    if cfg.get("parallel_footholds") != TRAJECTORY_VERSION or "rl_finetune" in cfg:
        parser.error("Expected a trajectory distillation checkpoint")
    if len(devices) != cfg.get("distill_world_size", 1):
        parser.error("Use the original GPU count")
    if ck["iteration"] >= cfg["mixed_schedule"]["end"]:
        parser.error("Saved training horizon already completed")
    teacher = (args.teacher or source.with_name("frozen_teacher.pt")).resolve(strict=True)
    if distill.digest(teacher) != cfg["teacher_sha256"]:
        parser.error("Teacher SHA256 differs from the frozen training teacher")
    if distill.digest(ROOT / "assets/t1.xml") != cfg["robot_sha256"]:
        parser.error("Use the original assets/t1.xml")
    distill._vision_geometry(SimpleNamespace(sync_read=True, robot_mesh_dir=args.robot_mesh_dir), cfg)
    if not {"optimizer", "auxiliary", "mix_g"} <= ck.keys():
        parser.error("Missing trainer state")
    if "v4_bias" in cfg and ck["iteration"] % cfg["layout_iters"]:
        parser.error("V4/V5 require a layout boundary")
    if ck.get("steps_collected") != ck["iteration"] * len(devices) * cfg["num_envs"] * cfg["steps"]:
        parser.error("Invalid global step count")
    version = "V5" if "v5_foot_rank" in cfg else "V4" if "v4_bias" in cfg else "V3"
    print(f"{version} #{ck['iteration']} -> #{cfg['mixed_schedule']['end']} | "
          f"GPU {args.gpus} x {cfg['num_envs']} | seed {cfg['seed']} | teacher #{cfg['teacher_iteration']} | "
          f"output {out}", flush=True)
    if not args.run:
        return
    out.mkdir(parents=True, exist_ok=False)
    for src, name, sha in ((source, "latest.pt", ck["sha256"]),
                           (teacher, "frozen_teacher.pt", cfg["teacher_sha256"])):
        with src.open("rb") as f, (out / name).open("xb") as dest:
            shutil.copyfileobj(f, dest)
        if distill.digest(out / name) != sha:
            raise RuntimeError(f"Source changed while copying {name}")
    command = ["bash", str(ROOT / "distill.sh"), "resume", "--resume", str(out / "latest.pt"),
               "--preset", distill.SYNC_PRESET, "--fast-distill", "--gpus", args.gpus,
               "--num-envs", str(cfg["num_envs"]), "--seed", str(cfg["seed"]),
               "--steps", str(cfg["steps"]), "--layout-iters", str(cfg["layout_iters"])]
    if args.robot_mesh_dir:
        command.extend(["--robot-mesh-dir", str(args.robot_mesh_dir.resolve())])
    os.execvpe("bash", command, dict(os.environ, PY=sys.executable))


if __name__ == "__main__":
    main()
