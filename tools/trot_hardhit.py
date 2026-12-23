"""Start an isolated 24-hour transfer from the 80-toy Trot Precision teacher."""

import argparse
import os
from pathlib import Path
import shlex
import sys
import time

import torch

from t1.domain import check_checkpoint
from t1.foot_scan import FOOT_SCAN_DIM
from t1.gait import teacher_clock_matches
from t1.physics_context import PHYSICS_DIM
from t1.physics_wm import VERSION as PHYSICS_VERSION
from tools.waypoint_trial import LAB_TROT_TASK, lab_c_course


CHECKPOINT = Path("runs/trot-precision-gpu7-50k-20261222-224454/latest.pt")
ENV = dict(TOY_CUDA_GRAPH="1", TOY_COMPILE="1", TOY_FUSED_WM="1", TOY_NET_PRECISION="fp32",
           WM_BATCH="1024", IMAGINATION_BATCH="4096", IMAGINATION_MICROBATCH="2048")


def preflight(path, iteration):
    """Validate metadata and actor inputs without initializing CUDA or the simulator."""
    ck = torch.load(path, map_location="meta", weights_only=True)
    if ck.get("iteration") != iteration:
        raise ValueError(f"Expected iteration {iteration}, found {ck.get('iteration')}")
    check_checkpoint(ck, "deploy")
    _, toys, seed = lab_c_course(ck).current()
    task, record, learner = ck["task"], ck["record"], ck["learner"]
    if (ck["format"] != "qyro_t1_tgi_v1" or ck["backend"] != "isaaclab" or ck["lab_task"] != LAB_TROT_TASK
            or ck["hidden"] != 1024 or ck["wheel_kd"] != .5 or toys != 80 or task["toys"] != 80
            or task["gait"] != "trot-precision" or task["speed"] != 1. or not teacher_clock_matches(task)):
        raise ValueError("Expected an 80-toy Isaac Lab Trot Precision teacher at 1.0 m/s")
    expected = dict(toys=80, teacher_speed=1., teacher_speed_cap=1., adaptive_speed=True,
                    speed_ramp_windows=3, fan_fov_deg=112, finish_lead_m=.15, toy_shapes="rich",
                    precision_weight=.25, deadline_weight=0., hard_hit_weight=0.)
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"Expected {key}={value}, found {record.get(key)}")
    if (learner["physics_version"] != PHYSICS_VERSION or learner["physics_dim"] != PHYSICS_DIM
            or learner["wheel_wm_version"] != 1 or learner["action_contract"] != "world_ik_v1"
            or learner["policy"]["obs_norm.mean"].numel() != 56
            or learner["policy"]["extra_norm.mean"].numel() != FOOT_SCAN_DIM + 16
            or not {"wm", "fpm"} <= learner.keys()):
        raise ValueError("Expected compatible timed WM, FPM and 9x9 world IK policy")
    cone = record.get("contact_cone", "pyramidal")
    if cone not in ("pyramidal", "elliptic"):
        raise ValueError(f"Unknown contact cone {cone}")
    return cone, seed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--expect-iteration", type=int, default=23350)
    parser.add_argument("--mode", choices=("closing", "gap", "control"), default="closing")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-only", action="store_true", help="Validate and print the command without starting")
    args = parser.parse_args(argv)
    out = args.out or Path(f"runs/trot-precision-hardhit-{args.mode}-{time.time_ns()}")
    if out.exists() or out.is_symlink():
        parser.error(f"Use a new output directory: {out}")
    try:
        cone, seed = preflight(args.checkpoint, args.expect_iteration)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(f"{args.checkpoint}: {exc}")
    cmd = [
        sys.executable, "-m", "tools.strict_timed", "--lab-task", LAB_TROT_TASK,
        "--init-from", str(args.checkpoint.resolve()), "--device", "cuda:0", "--lab-graph",
        "--num-envs", "1024", "--rollout", "40", "--teacher-speed", "1.0",
        "--speed-ramp-windows", "3", "--adaptive-speed", "--precision-weight", "0.25",
        "--toy-shapes", "rich", "--fan-fov-deg", "112", "--finish-lead-m", "0.15",
        "--dr-profile", "deploy", "--physics-wm", "timed", "--contact-cone", cone,
        "--risk-feedback", "on", "--event-weight", "3.75", "--deadline-weight", "0",
        "--hard-hit-model", "closing" if args.mode == "closing" else "gap",
        "--hard-hit-weight", "0" if args.mode == "control" else "1",
        "--seconds", "86400", "--budget", "86400", "--snapshot-at", "3000", "--out", str(out),
    ]
    env = ENV.copy()
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    print(f"Trot #{args.expect_iteration} -> {args.mode}, 80 toys, seed {seed}")
    print(shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *cmd]), flush=True)
    if not args.check_only:
        out.mkdir(parents=True, exist_ok=False)
        os.execve(sys.executable, cmd, {**os.environ, **env})


if __name__ == "__main__":
    main()
