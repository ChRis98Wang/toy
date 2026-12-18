"""Run the learned controller in mjlab. Headless by default, optional local viewer."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

import mujoco
import torch

from .learner import Learner
from .sim import Simulator, DT, replay_waypoint_mode
from .task import Task
from .train import load, stack, statistics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/latest.pt"))
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--waypoint-mode", choices=("straight", "fan"), help="Override the checkpoint waypoint mode")
    p.add_argument("--dr-profile", choices=("off", "dynamics", "deploy"), default="off")
    p.add_argument("--device", default="cpu")
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--seed", type=int, help="Override the training layout seed")
    p.add_argument("--mixed-start", action="store_true", help="Probe a collision-free interior start")
    p.add_argument(
        "--reference", action="store_true", help="Evaluate the open-loop gait baseline without the policy"
    )
    opts = p.parse_args()
    if opts.steps < 1:
        p.error("steps must be positive")
    torch.set_num_threads(2)
    ck = load(opts.checkpoint)
    mode = replay_waypoint_mode(ck, opts.waypoint_mode)
    cfg = dict(ck["task"], waypoint_mode=mode, dr_profile=opts.dr_profile)
    if opts.seed is not None:
        cfg["seed"] = opts.seed
    torch.manual_seed(cfg["seed"])
    task = Task(opts.device, **cfg)
    env = Simulator(
        task, 1, opts.device, ck["wheel_kd"], mixed_start=opts.mixed_start, episode_steps=opts.steps,
        replay_fan_seed=cfg["seed"] if mode == "fan" else None, replay_profile=opts.dr_profile,
        replay_dynamics_seed=cfg["seed"] if opts.dr_profile != "off" else None,
    )
    if not opts.reference:
        learner = Learner(task, opts.device, ck["hidden"])
        learner.load_state_dict(ck["learner"])
    display = nullcontext()
    if opts.viewer:
        from mujoco import viewer
        from .visual import display_model

        shown = display_model(task.toys, ck["wheel_kd"])
        data = mujoco.MjData(shown)
        display = viewer.launch_passive(shown, data, show_left_ui=False, show_right_ui=False)
    rows, infos = [], []
    with display as window:
        if window:
            window.cam.distance = 1.75
            window.cam.azimuth = 125
            window.cam.elevation = -26
        for _ in range(opts.steps):
            tic = time.monotonic()
            state = env.state()
            if env.feedback is not None:
                state = env.feedback.observe(state)
            if opts.reference:
                a = task.reference_action(task.advance(env.phase))
            else:
                a = learner.act(state, env.prev, env.phase, remaining=env.remaining, route=env.route)
            row, info = env.step(a)
            rows.append(row)
            infos.append(info)
            if window:
                if not window.is_running():
                    break
                data.qpos[:] = info["qpos"][0].cpu().numpy()
                mujoco.mj_forward(shown, data)
                window.cam.lookat[:] = data.qpos[:3] + [0.2, 0, -0.13]
                window.sync()
                time.sleep(max(0.0, DT - (time.monotonic() - tic)))
            if row["done"].item():
                break
    print(
        json.dumps(
            dict(
                iteration=ck["iteration"],
                seed=cfg["seed"], waypoint_mode=mode, dr_profile=opts.dr_profile,
                steps=len(rows),
                displacement_m=float(rows[-1]["next_s"][0][0, 0] - rows[0]["s"][0][0, 0]),
                **statistics(task, stack(rows), stack(infos)),
            ),
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
