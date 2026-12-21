"""Time-budgeted T1 curriculum, with immutable snapshots for Colab downloads."""

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import math
import os
import time
import zipfile
from pathlib import Path

# One independent terrain per block, keeping 101, 102, 103 out of training.
# Edges are fractions of the time available after GPU setup.
SCHEDULE = ((.05, "flat", 0), (.20, "sparse", 32), (.40, "medium", 64),
            (.85, "dense", 112), (1., "mixed", None))
MIXED = (32, 64, 96, 112, 128, 96, 112, 128, 112)


def course(elapsed, budget, block_seconds=600):
    start = 0.
    for index, (edge, name, toys) in enumerate(SCHEDULE):
        if elapsed < edge * budget or index == len(SCHEDULE) - 1:
            block = max(0, int((elapsed - start * budget) / block_seconds))
            if toys is None:
                toys = MIXED[block % len(MIXED)]
            seed = 7 if block == 0 or toys == 0 else 1000 * (index + 1) + block
            return name, toys, seed
        start = edge


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False) + "\n")
    os.replace(tmp, path)


class Publisher:
    """Publish a checkpoint and only its new metric rows. Index is replaced last."""

    def __init__(self, out, start):
        self.out, self.start = out, start
        self.offset = 0
        self.episode_offset = 0
        self.parts = []
        self.progress("starting")

    def progress(self, status, **kwargs):
        atomic_json(self.out / "progress.json", dict(
            status=status, start=self.start, parts=self.parts, **kwargs,
        ))

    def publish(self, record, final=False):
        number = len(self.parts)
        target = self.out / f"part-{number:04d}.zip"
        tmp = target.with_suffix(".tmp")
        with (self.out / "metrics.jsonl").open("rb") as metrics:
            metrics.seek(self.offset)
            rows = metrics.read()
            end = metrics.tell()
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
            z.write(self.out / "latest.pt", "latest.pt")
            z.writestr("metrics.jsonl", rows)
            episodes = self.out / "episodes.jsonl"
            if episodes.is_file():
                with episodes.open("rb") as stream:
                    stream.seek(self.episode_offset)
                    z.writestr("episodes.jsonl", stream.read())
                    self.episode_offset = stream.tell()
            if (self.out / "dr_resolved.json").is_file():
                z.write(self.out / "dr_resolved.json", "dr_resolved.json")
        os.replace(tmp, target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        self.parts.append(dict(through=record["iteration"], sha256=digest))
        self.offset = end
        self.progress("finished" if final else "running", record=record)
        print(f"published {target.name} through iteration {record['iteration']}", flush=True)


def train(args, publisher, ck, deadline):
    import torch
    from t1.train import save, source_hash, stack, statistics
    from t1.learner import Learner
    from t1.task import Task
    from t1.sim import Simulator
    from t1.warmup import TrainingPhases, Warmup

    device = args.device
    torch.set_num_threads(2)
    torch.manual_seed(7)
    cfg = ck["task"].copy()
    warmup = Warmup.resolve(args, ck)
    phases = TrainingPhases(warmup)
    agent = env = current = None
    digest = source_hash()
    runner = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    it = ck["iteration"]
    begin = time.monotonic()
    budget = deadline - begin
    if budget <= 0:
        raise TimeoutError("No time left for training")
    next_publish = policy_begin = begin
    while time.monotonic() < deadline:
        started = time.monotonic()
        warming = it < warmup.wm_only_iters
        if warming:
            policy_begin = started
        stage = course(started - policy_begin, deadline - policy_begin, args.block_seconds)
        scene = (stage, warming)
        reset = current != scene
        if reset:
            name, toys, seed = stage
            cfg.update(toys=toys, seed=seed)
            print("course", name, cfg, flush=True)
            if env is not None:
                del env
                gc.collect()
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
            task = Task(device, **cfg, reward_profile="legacy")
            try:
                env = Simulator(task, args.num_envs, device, ck["wheel_kd"], mixed_start=bool(toys))
            except RuntimeError as exc:
                if "No collision-free starts" not in str(exc):
                    raise
                print("No interior start, using start line", flush=True)
                env = Simulator(task, args.num_envs, device, ck["wheel_kd"])
            if agent is None:
                agent = Learner(task, device, ck["hidden"], args.horizon)
                agent.load_state_dict(ck["learner"])
                torch.set_rng_state(ck["rng"])
                if device.startswith("cuda") and ck.get("cuda_rng") is not None:
                    torch.cuda.set_rng_state(ck["cuda_rng"], device)
            else:
                agent.task = task
            current = scene
        prefill = phases.begin(agent, it + 1, reset=reset)
        # Slow the residual actor while the dynamics model catches up with the new course.
        actor_lr = 0. if warming else (1e-5 if name == "flat" else 3e-5)
        for group in agent.optimizers["policy"].param_groups:
            group["lr"] = actor_lr
        rows, infos = [], []
        for _ in range(args.rollout + prefill):
            action = agent.act(env.state(), env.prev, env.phase, env.held, remaining=env.remaining, noise_std=.075)
            row, info = env.step(action)
            rows.append(row)
            infos.append(info)
        batch = stack(rows)
        metrics = statistics(task, batch, stack(infos))
        losses = phases.update(agent, batch)
        if not all(math.isfinite(v) for v in losses.values() if isinstance(v, (int, float))):
            raise FloatingPointError(f"Nonfinite loss at {it + 1}")
        it += 1
        now = time.monotonic()
        if warming:
            policy_begin = now
        record = dict(iteration=it, steps=len(rows) * args.num_envs, stage=name,
                      toys=toys, seed=seed, actor_lr=actor_lr, source=digest, runner=runner,
                      elapsed_s=round(now - started, 3), run_s=round(now - begin, 2),
                      **metrics, **losses)
        line = json.dumps(record, allow_nan=False)
        with (args.out / "metrics.jsonl").open("a") as stream:
            stream.write(line + "\n")
        if it % 30 == 0 or it == ck["iteration"] + 1:
            print(line, flush=True)
        final = now + max(1., now - started) >= deadline
        publish = final or now >= next_publish
        if publish or it % 60 == 0:
            save(args.out, dict(
                format=ck["format"], task=cfg, learner=agent.state_dict(), warmup=asdict(warmup), hidden=ck["hidden"],
                iteration=it, wheel_kd=ck["wheel_kd"], rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(device) if device.startswith("cuda") else None,
                source=digest, runner=runner, record=record,
            ))
        if publish:
            publisher.publish(record, final)
            next_publish = now + args.sync_seconds
        if final:
            return
    # A slow filesystem write can use up the final second.
    if publisher.parts and publisher.parts[-1]["through"] == it:
        publisher.progress("finished", record=record)
    else:
        raise TimeoutError("Budget expired before last update")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds", type=float, required=True)
    p.add_argument("--resume", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--rollout", type=int, default=40)
    p.add_argument("--horizon", type=int, choices=(32,), default=32)
    p.add_argument("--sync-seconds", type=int, default=300)
    p.add_argument("--block-seconds", type=int, default=600)
    from t1.warmup import Warmup
    Warmup.add_options(p)
    args = p.parse_args()
    if not 0 < args.seconds <= 36000 or min(args.sync_seconds, args.num_envs,
            args.rollout, args.horizon, args.block_seconds) < 1:
        p.error("Expected 0 < seconds <= 36000 and positive counters")
    deadline = time.monotonic() + args.seconds
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / name).exists() for name in ("progress.json", "metrics.jsonl", "latest.pt")):
        raise FileExistsError("Use a fresh output directory")
    from t1.train import load
    ck = load(args.resume)
    publisher = Publisher(args.out, ck["iteration"])
    try:
        train(args, publisher, ck, deadline)
    except BaseException as exc:
        publisher.progress("error", error=str(exc)[:500])
        raise


if __name__ == "__main__":
    main()
