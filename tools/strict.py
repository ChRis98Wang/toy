"""Train or evaluate TGI with immediate termination for excessive contact with toys."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

from qyro_t1 import STRICT_ID
from qyro_t1.contacts import DEFAULT_LIMIT_N
from qyro_t1.guidance import Guidance
from qyro_t1.registry import env_cfg
from t1.domain import add_option, check_checkpoint, manifest
from t1.learner import Learner
from t1.train import load
from tools.probes import BODIES


def train(args):
    if any((args.out / n).exists() for n in ("latest.pt", "metrics.jsonl", "dr_resolved.json")):
        raise FileExistsError("Select a new --out directory to preserve previous weights")
    cfg = env_cfg(limit_n=args.limit_n, seed=args.seed, toys=args.toys, dr_profile=args.dr_profile)
    if args.resume:
        check_checkpoint(load(args.resume), args.dr_profile)
    cfg.scene.num_envs = args.num_envs
    cfg.actions["legs"].mixed_start = not args.start_line_only
    opts = asdict(load_rl_cfg(STRICT_ID))
    opts["num_steps_per_env"] = args.rollout
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=args.device), clip_actions=1.0)
    try:
        runner = load_runner_cls(STRICT_ID)(env, opts, args.out, args.device)
        if args.resume:
            runner.load(args.resume)
        runner.learn(args.iters)
    finally:
        env.close()


@torch.no_grad()
def evaluate(args, seed):
    # Pair both diagonals at the same starting line for every controller.
    cfg = env_cfg(play=True, limit_n=args.limit_n, seed=seed, toys=args.toys, dr_profile=args.dr_profile)
    modes = ["clearance", "placement", "both"] if args.guidance else []
    cfg.scene.num_envs = n = 2 * (1 + len(args.checkpoint) + len(modes))
    cfg.episode_length_s = args.steps * 0.02
    env = ManagerBasedRlEnv(cfg, device=args.device)
    try:
        legs = env.action_manager.get_term("legs")
        agents, labels = [], ["reference"]
        for path in args.checkpoint:
            ck = load(path)
            if ck["wheel_kd"] != legs.kd or any(
                ck["task"][k] != legs.settings[k] for k in ("frequency", "speed", "lift", "duty")
            ):
                raise ValueError(f"Gait or damping mismatch for {path}")
            agent = Learner(legs.task, args.device, ck["hidden"])
            agent.load_state_dict(ck["learner"])
            labels.append(f"{path.name}@{ck['iteration']}")
            agents.append(agent)
        guided = {mode: Guidance(legs.task, 2) for mode in modes}
        labels.extend(modes)
        env.reset()
        metadata = {} if args.dr_profile == "off" else {
            "domain": manifest(env, args.dr_profile, seed, args.toys, evaluation=True)
        }
        legs.phase[:] = torch.tensor([0.0, 0.5] * (n // 2), device=args.device)
        live = torch.ones(n, dtype=torch.bool, device=args.device)
        landings = torch.zeros(n, dtype=torch.long, device=args.device)
        precise = torch.zeros_like(landings)
        for step in range(1, args.steps + 1):
            action = torch.zeros_like(legs.prev)
            state = legs.state()
            for j, agent in enumerate(agents, start=1):
                sl = slice(2 * j, 2 * j + 2)
                action[sl] = agent.act(tuple(x[sl] for x in state), legs.prev[sl], legs.phase[sl])
            for j, (mode, controller) in enumerate(guided.items(), start=1 + len(agents)):
                sl = slice(2 * j, 2 * j + 2)
                action[sl] = controller.act(
                    tuple(x[sl] for x in state),
                    legs.phase[sl],
                    placement=mode != "clearance",
                    clearance=mode != "placement",
                )
                legs.external_block[sl] = controller.blocked.any(-1)
            _, _, terminated, timeout, _ = env.step(action)
            b, info = legs.transition, legs.info
            stop = live & (terminated | timeout)
            x = legs.task.feet(b["next_s"])[..., 0]
            td = info["touchdown"] & (x >= 0.30) & (x <= 2.90)
            landings += td.sum(-1)
            precise += (td & info["target_valid"] & ~info["unsafe"] & ~info["foot_toy"] & (info["error"] <= 0.05)).sum(-1)
            for i in stop.nonzero(as_tuple=True)[0].tolist():
                body = int(info["first_toy_body"][i])
                substep = int(info["first_toy_substep"][i])
                reason = next(
                    (k for k in ("toy_termination", "target_blocked", "fall", "outside", "goal") if bool(info[k][i])),
                    "timeout",
                )
                support = None
                if 0 <= body < 12:
                    stance = legs.task.gait.clock(legs.task.advance(b["phase"]))[0]
                    support = bool(stance[i, body % 4])
                yield dict(
                    **metadata,
                    seed=seed,
                    toys=args.toys,
                    limit_n=args.limit_n,
                    controller=labels[i // 2],
                    phase=0.5 * (i % 2),
                    steps=step,
                    reason=reason,
                    x_m=float(b["next_s"][0][i, 0]),
                    field_landings=int(landings[i]),
                    precise=int(precise[i]),
                    first_body=BODIES[body] if body >= 0 else None,
                    clock_stance=support,
                    first_substep=substep or None,
                    first_force_n=float(info["first_toy_force_n"][i]),
                    peak_force_n=float(info["peak_toy_force_n"][i]),
                )
            live &= ~stop
            if not live.any():
                break
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    training = modes.add_parser("train")
    testing = modes.add_parser("eval")
    for mode in (training, testing):
        mode.add_argument("--toys", type=int, default=112)
        mode.add_argument("--limit-n", type=float, default=DEFAULT_LIMIT_N)
        mode.add_argument("--device", default="cpu" if mode is testing else "cuda:0")
    training.add_argument("--resume", type=Path)
    training.add_argument("--iters", type=int, default=10)
    training.add_argument("--num-envs", type=int, default=64)
    training.add_argument("--rollout", type=int, default=40)
    training.add_argument("--seed", type=int, default=7)
    training.add_argument("--start-line-only", action="store_true")
    training.add_argument("--out", type=Path, required=True)
    testing.add_argument("--checkpoint", nargs="*", type=Path, default=[])
    testing.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103])
    testing.add_argument("--steps", type=int, default=900)
    testing.add_argument("--output", type=Path)
    testing.add_argument(
        "--guidance", action="store_true", help="Compare clearance and terrain-guided placement"
    )
    add_option(training)
    add_option(testing, evaluation=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode == "train":
        if min(args.iters, args.num_envs, args.rollout) < 1:
            parser.error("iterations, environments and rollout length must be positive")
        return train(args)
    if not 1 <= args.steps <= 900:
        parser.error("steps must be between 1 and 900")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = [r for seed in args.seeds for r in evaluate(args, seed)]
    result = "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
    print(result, end="")
    if args.output:
        with args.output.open("x") as f:
            f.write(result)


if __name__ == "__main__":
    main()
