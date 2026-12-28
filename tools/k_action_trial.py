"""Freeze one live observer checkpoint, run held-out simulation, prepare (never launch) paired forks."""
from pathlib import Path
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "student"), str(ROOT)]

from forget_me_not.t1 import action_risk, action_risk_validation, distill


def _snapshot(source, dest):
    """One descriptor pins the complete file even if the trainer replaces latest.pt."""
    with source.open("rb") as src, dest.open("xb") as dst:
        shutil.copyfileobj(src, dst)


def prepare(args):
    src = args.checkpoint.resolve(strict=True)
    if src.name != "latest.pt":
        raise ValueError("Use the observer train/latest.pt, not the deployment payload")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    frozen = out / "snapshot.pt"
    _snapshot(src, frozen)
    ck = torch.load(frozen, map_location="meta", weights_only=True)
    cfg, state = ck["config"], ck.get("action_risk", {})
    if (cfg.get("action_risk") not in (action_risk.VERSION, action_risk.MULTI) or not state.get("updates")
            or "guide" in state or not cfg.get("motion_k")):
        raise ValueError("Expected an unguided K-Motion action-risk observer after exploration starts")
    gate = action_risk.validation(cfg["action_risk"])
    start = ck["iteration"]
    end = start + action_risk.LIFETIME
    if start % cfg["layout_iters"] or end > cfg["mixed_schedule"]["end"]:
        raise ValueError("Need a layout boundary with at least 600 planned iterations left")
    if ck["mix_g"]["stage"] < (1 if args.toys == 24 else 2):
        raise ValueError("Wait for the course to reach the requested density")
    mesh = args.robot_mesh_dir.resolve(strict=True) if args.robot_mesh_dir else None
    args.robot_mesh_dir, args.sync_read = mesh, True
    distill._vision_geometry(args, cfg)
    geom = ["--robot-mesh-dir", str(mesh)] if mesh else []
    teacher = out / "frozen_teacher.pt"
    _snapshot(src.parent / teacher.name, teacher)
    if distill.digest(teacher) != cfg["teacher_sha256"]:
        raise ValueError("Wrong frozen teacher")
    probe = out / "probe"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT / "student"), str(ROOT),
                                                       os.environ.get("PYTHONPATH", ""))))
    subprocess.run([sys.executable, "-m", "forget_me_not.t1.k_action_pairs",
                    "--checkpoint", str(frozen), "--out", str(probe), "--toys", str(args.toys),
                    "--seed", str(args.seed), "--layouts", str(args.layouts),
                    "--num-envs", str(args.num_envs), *geom], check=True, cwd=ROOT, env=env)
    pairs = probe / "pairs.jsonl"
    try:
        scores = gate.validate_pairs(pairs, frozen)
    except gate.GateRejected as exc:
        # Keep a machine-readable negative result. Corrupt exports and
        # mismatched checkpoints must never have a scientific report.
        (out / "rejected.json").write_text(json.dumps(exc.report, indent=2, allow_nan=False) + "\n")
        raise
    (out / "gate.json").write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    for name in ("control", "guided"):
        target = out / name
        target.mkdir()
        latest = target / "latest.pt"
        _snapshot(frozen, latest)
        _snapshot(teacher, target / teacher.name)
        flags = ["--resume", str(latest), "--preset", distill.SYNC_PRESET, "--fast-distill",
                 "--num-envs", str(cfg["num_envs"]), "--steps", str(cfg["steps"]),
                 "--seed", str(cfg["seed"]), "--stop-after", str(end), *geom]
        if name == "guided":
            flags.extend(["--action-risk-pairs", str(pairs)])
        distill.options(["--toy-root", str(ROOT), *flags])
        script = out / (name + ".sh")
        script.write_text('#!/bin/bash\nset -euo pipefail\ncd ' + shlex.quote(str(ROOT))
                          + '\ntest ! -e ' + shlex.quote(str(target / "metrics.jsonl"))
                          + '\nexport CUDA_VISIBLE_DEVICES="${GPU:?Set one free GPU}"\nexec '
                          + shlex.join(["bash", "distill.sh", "resume", *flags]) + '\n')
        print(f"Ready, not launched: GPU=<free index> bash {shlex.quote(str(script))}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--robot-mesh-dir", type=Path)
    parser.add_argument("--toys", type=int, choices=(24, 48, 64, 80), default=80)
    parser.add_argument("--layouts", type=int, default=12)
    parser.add_argument("--seed", type=int, default=891730)
    parser.add_argument("--num-envs", type=int, default=512)
    args = parser.parse_args(argv)
    if (args.layouts < action_risk_validation.MIN_LAYOUTS or
            args.num_envs < action_risk_validation.MIN_PER_LAYOUT or
            args.layouts * args.num_envs < action_risk_validation.MIN_PAIRS):
        parser.error("Insufficient independent layouts or paired samples for the gate")
    try:
        prepare(args)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
