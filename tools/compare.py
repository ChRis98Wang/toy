"""Compare the reference gait and standalone policy on identical held-out courses."""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t1.learner import Learner
from t1.sim import Simulator, replay_waypoint_mode
from t1.task import Task
from t1.train import load, stack, statistics


def compare(ck, seed, steps, *, waypoint_mode=None):
    torch.manual_seed(seed)
    mode = replay_waypoint_mode(ck, waypoint_mode)
    task = Task("cpu", **dict(ck["task"], seed=seed, waypoint_mode=mode))
    # One pair per initial diagonal. Only the first episode counts for each.
    env = Simulator(
        task, 4, "cpu", ck["wheel_kd"], episode_steps=steps,
        replay_fan_seed=seed if mode == "fan" else None,
    )
    env.phase[:] = torch.tensor([0.0, 0.0, 0.5, 0.5])
    learner = Learner(task, "cpu", ck["hidden"])
    learner.load_state_dict(ck["learner"])
    rows, infos = [], []
    for _ in range(steps):
        action = torch.empty_like(env.prev)
        action[::2] = task.reference_action(task.advance(env.phase[::2]))
        action[1::2] = learner.act(
            tuple(x[1::2] for x in env.state()), env.prev[1::2], env.phase[1::2],
            remaining=env.remaining[1::2], route=None if env.route is None else env.route[1::2],
        )
        transition, info = env.step(action)
        rows.append(transition)
        infos.append(info)
    batch = stack(rows)
    info = stack(infos)
    for i in range(4):
        done = batch["done"][:, i].nonzero()
        end = int(done[0, 0]) + 1 if len(done) else steps

        def select(x):
            return x[:end, i : i + 1]

        b = {
            k: tuple(map(select, v)) if isinstance(v, tuple) else select(v)
            for k, v in batch.items()
        }
        metrics = statistics(task, b, {k: select(v) for k, v in info.items()})
        yield dict(
            seed=seed, waypoint_mode=mode,
            phase=0 if i < 2 else 0.5,
            controller="policy" if i % 2 else "reference",
            iteration=ck["iteration"],
            steps=end,
            x_m=b["next_s"][0][-1, 0, 0].item(),
            **metrics,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="runs/latest.pt")
    p.add_argument("--waypoint-mode", choices=("straight", "fan"), help="Override the checkpoint waypoint mode")
    p.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103])
    p.add_argument("--steps", type=int, default=900)
    p.add_argument("--toys", type=int, help="Override checkpoint density for matched comparisons")
    opts = p.parse_args()
    if not 1 <= opts.steps <= 900:
        p.error("steps must be between 1 and 900")
    torch.set_num_threads(2)
    ck = load(opts.checkpoint)
    if opts.toys is not None:
        if not 0 <= opts.toys <= 128:
            p.error("toys must be between 0 and 128")
        ck["task"] = dict(ck["task"], toys=opts.toys)
    for seed in opts.seeds:
        for row in compare(ck, seed, opts.steps, waypoint_mode=opts.waypoint_mode):
            print(json.dumps(dict(row, toys=ck["task"]["toys"]), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
