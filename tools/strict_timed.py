"""Time-bounded strict TGI curriculum. The first segment never imports a checkpoint."""

import argparse
import gc
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv

from qyro_t1.contacts import DEFAULT_LIMIT_N
from qyro_t1.guidance import Guidance
from qyro_t1.registry import env_cfg, resolve_gait
from t1.domain import add_option, check_checkpoint, pack_checkpoint, write_manifest
from t1.gait import GAITS
from t1.learner import Learner
from t1.task import DEFAULT_REWARD, TROT_CLEARANCE
from t1.train import load, save, source_hash, stack, statistics
from tools.strict_course import StrictCourse
from tools.timed_train import Publisher


class GuidedLearner(Learner):
    """Supervise the residual actor with terrain-aware IK only during training."""

    def _imagine(self, batch):
        loss, features, target, alive, stats = super()._imagine(batch)
        state, phase = batch["s"], batch["phase"]
        with torch.no_grad():
            obs = self.task.proprio(state, batch["prev_action"], phase)
            scans = self._scan(state, obs, batch.get("held"))
        error = (self.policy(obs, scans) - batch["teacher"]).square().mean(-1)
        valid = batch["teacher_valid"]
        mse = (error * valid).sum() / valid.sum().clamp_min(1)
        stats["teacher_mse"] = mse.detach()
        return loss + self.teacher_weight * mse, features, target, alive, stats


def digest(continuing=False):
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for file in [Path(__file__), *sorted((root / "qyro_t1").glob("*.py"))]:
        h.update(file.name.encode() + b"\0" + file.read_bytes())
    if not continuing:
        h.update((root / "tools/strict_course.py").read_bytes())
    return h.hexdigest()


def train(args, pub, ck, deadline):
    device = args.device
    check_checkpoint(ck, args.dr_profile)
    gait = resolve_gait(args.gait, [ck] if ck else [])
    if args.reward_profile == TROT_CLEARANCE and gait != "trot":
        raise ValueError(f"--reward-profile {TROT_CLEARANCE} requires --gait trot")
    torch.set_num_threads(2)
    torch.manual_seed(7)
    source, runner = source_hash(), digest()
    base = ck["record"]["run_s"] if ck else 0
    iteration = ck["iteration"] if ck else 0
    if ck and (
        ck.get("runner") != runner
        or ck.get("source") != source
        or ck.get("toy_limit_n") != args.limit_n
        or ck.get("budget_s") != args.budget
        or ck["record"].get("reward_profile", "legacy") != args.reward_profile
    ):
        raise ValueError("Only a matching strict curriculum can be continued")
    success = StrictCourse.restore(ck, args.success_episodes, args.num_envs)
    begin = time.monotonic()
    publish_at = begin
    env = agent = current = None
    while time.monotonic() < deadline:
        start = time.monotonic()
        elapsed = base + start - begin
        if elapsed >= args.budget:
            break
        stage = success.stage()
        name, toys, seed = stage
        if stage != current:
            if env is not None:
                env.close()
                env = legs = teacher = None
                gc.collect()
            cfg = env_cfg(limit_n=args.limit_n, seed=seed, toys=toys, dr_profile=args.dr_profile, gait=gait)
            cfg.scene.num_envs = args.num_envs
            cfg.seed = seed
            env = ManagerBasedRlEnv(cfg, device=device)
            legs = env.action_manager.get_term("legs")
            legs.task.reward_profile = args.reward_profile
            if agent is None:
                agent = GuidedLearner(legs.task, device)
                if ck:
                    agent.load_state_dict(ck["learner"])
                    torch.set_rng_state(ck["rng"])
                    if device.startswith("cuda") and ck["cuda_rng"] is not None:
                        torch.cuda.set_rng_state(ck["cuda_rng"], device)
            else:
                agent.task = legs.task
            legs.agent = agent
            teacher = Guidance(legs.task, args.num_envs)
            env.reset()
            write_manifest(args.out, env, args.dr_profile, seed, toys, stage=name)
            current = stage
        agent.teacher_weight, actor_lr = success.training_params()
        for group in agent.optimizers["policy"].param_groups:
            group["lr"] = actor_lr
        rows, infos = [], []
        for _ in range(args.rollout):
            state = legs.state()
            guide = teacher.act(state, legs.phase)
            action = agent.act(state, legs.prev, legs.phase, legs.held)
            env.step(action + 0.05 * torch.randn_like(action))
            rows.append(dict(legs.transition, teacher=guide, teacher_valid=~teacher.blocked.any(-1)))
            infos.append(legs.info)
            reset = legs.transition["done"][:, None]
            teacher.start.masked_fill_(reset[..., None], 0)
            teacher.offset.masked_fill_(reset[..., None], 0)
            teacher.last.masked_fill_(reset, True)
            teacher.swing_height.masked_fill_(reset, 0)
            teacher.blocked.masked_fill_(reset, False)
            teacher.target_xy.masked_fill_(reset[..., None], float("nan"))
        batch, info = stack(rows), stack(infos)
        metrics = statistics(legs.task, batch, info)
        metrics.update(success.observe(batch, info))
        losses = agent.update(batch)
        iteration += 1
        now = time.monotonic()
        record = dict(
            iteration=iteration,
            steps=args.num_envs * args.rollout,
            stage=name,
            toys=toys,
            seed=seed,
            actor_lr=actor_lr,
            source=source,
            runner=runner,
            elapsed_s=round(now - start, 3),
            run_s=round(base + now - begin, 3),
            teacher_weight=agent.teacher_weight,
            dr_profile=args.dr_profile,
            gait=gait,
            reward_profile=legs.task.reward_profile,
            toy_limit_n=args.limit_n,
            toy_terminations=int(info["toy_termination"].sum()),
            max_toy_force_n=float(info["peak_toy_force_n"].max()),
            **metrics,
            **losses,
        )
        line = json.dumps(record, allow_nan=False)
        with (args.out / "metrics.jsonl").open("a") as f:
            f.write(line + "\n")
        final = now + max(1.0, now - start) >= deadline or record["run_s"] >= args.budget
        if final or now >= publish_at:
            save(
                args.out,
                dict(
                    **pack_checkpoint(args.dr_profile),
                    format="qyro_t1_tgi_v1",
                    task=legs.settings,
                    hidden=1024,
                    toy_limit_n=args.limit_n,
                    learner=agent.state_dict(),
                    iteration=iteration,
                    wheel_kd=legs.kd,
                    rng=torch.get_rng_state(),
                    budget_s=args.budget,
                    strict_course=asdict(success),
                    cuda_rng=torch.cuda.get_rng_state(device)
                    if device.startswith("cuda")
                    else None,
                    source=source,
                    runner=runner,
                    record=record,
                ),
            )
            pub.publish(record, final)
            print(line, flush=True)
            publish_at = now + args.sync_seconds
        elif metrics.get("strict_decision", "collect") != "collect":
            print(line, flush=True)
        if final:
            env.close()
            return
    if pub.parts and pub.parts[-1]["through"] == iteration:
        pub.progress("finished", record=record)
    else:
        raise TimeoutError("Not enough time for an update")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--budget", type=float, default=86400)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--limit-n", type=float, default=DEFAULT_LIMIT_N)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--rollout", type=int, default=40)
    parser.add_argument("--block-seconds", type=int, default=600,
                        help="Ignored for strict training, retained for compatibility")
    parser.add_argument("--success-episodes", type=int,
                        help="Start-line episodes per strict layout (default: max(128, 2 * num_envs))")
    parser.add_argument("--sync-seconds", type=int, default=300)
    parser.add_argument("--gait", choices=GAITS, help="Default to the checkpoint gait, otherwise trot")
    parser.add_argument("--reward-profile", choices=("legacy", DEFAULT_REWARD, TROT_CLEARANCE), default=DEFAULT_REWARD)
    add_option(parser)
    args = parser.parse_args()
    if args.success_episodes is not None and args.success_episodes < 1:
        parser.error("--success-episodes must be positive")
    if (
        not 0 < args.seconds <= args.budget <= 86400
        or min(args.num_envs, args.rollout, args.block_seconds, args.sync_seconds) < 1
    ):
        parser.error("Use positive counts and 0 < seconds <= budget <= 86400")
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / name).exists() for name in ("progress.json", "metrics.jsonl", "latest.pt", "dr_resolved.json")):
        raise FileExistsError("Use a fresh output directory")
    ck = load(args.resume) if args.resume else None
    pub = Publisher(args.out, ck["iteration"] if ck else 0)
    try:
        train(args, pub, ck, time.monotonic() + args.seconds)
    except BaseException as exc:
        pub.progress("error", error=str(exc)[:500])
        raise


if __name__ == "__main__":
    main()
