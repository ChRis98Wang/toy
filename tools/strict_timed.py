"""Time-bounded TGI curricula with strict or continuing toy contacts."""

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
from qyro_t1.curriculum import ContactCurriculum, penalty_scale
from qyro_t1.episode_log import record_episodes
from qyro_t1.registry import env_cfg, resolve_gait
from t1.domain import add_option, check_checkpoint, pack_checkpoint, write_manifest
from t1.gait import GAITS, gait_key
from t1.learner import Learner
from t1.task import DEFAULT_REWARD
from t1.train import load, save, source_hash, stack, statistics
from tools.strict_course import CONTACT_MIGRATION, StrictCourse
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


def init_from(agent, legs, ck):
    """Transfer only the three shared networks. A new return needs a fresh critic."""
    task = ck["task"]
    if (
        ck["hidden"] != 1024 or ck["wheel_kd"] != legs.kd
        or task.get("gait", "trot") not in ("cat", "cat-smooth")
        or gait_key(task) != gait_key(legs.settings)
        or ck["learner"]["policy"]["extra_norm.mean"].numel() != agent.policy.extra_norm.mean.numel()
    ):
        raise ValueError("--init-from requires a T1 cat policy and matching gait and damping")
    for key in ("policy", "wm", "fpm"):
        agent.models[key].load_state_dict(ck["learner"][key])


def train(args, pub, ck, deadline):
    device = args.device
    check_checkpoint(ck, args.dr_profile)
    gait = resolve_gait(args.gait, [ck] if ck else [], continuing=args.continue_on_contact, training=True)
    if args.continue_on_contact and gait not in ("cat", "cat-smooth"):
        raise ValueError("Continuing training on this branch requires --gait cat or cat-smooth")
    torch.set_num_threads(2)
    torch.manual_seed(7)
    source, runner = source_hash(), digest(args.continue_on_contact)
    base = ck["record"]["run_s"] if ck else 0
    iteration = ck["iteration"] if ck else 0
    if ck and (
        (ck.get("runner") != runner and not (
            args.continue_on_contact and (ck.get("runner"), runner) == CONTACT_MIGRATION
        ))
        or ck.get("source") != source
        or ck.get("continue_on_contact", False) != args.continue_on_contact
        or (args.continue_on_contact and ck.get("block_seconds") != args.block_seconds)
        or ck.get("toy_limit_n") != args.limit_n
        or ck.get("budget_s") != args.budget
        or ck["record"].get("reward_profile", "legacy") != args.reward_profile
    ):
        raise ValueError("Resume requires matching source, curriculum, budget, limit and reward settings")
    curriculum = success = None
    initial = None
    if args.continue_on_contact:
        curriculum = ContactCurriculum(**ck["contact_curriculum"]) if ck else ContactCurriculum()
        if args.init_from:
            initial = load(args.init_from)
            check_checkpoint(initial, args.dr_profile)
            resolve_gait(gait, [initial])
    else:
        success = StrictCourse.restore(ck, args.success_episodes, args.num_envs)
    init_iteration = initial["iteration"] if initial else (ck or {}).get("init_iteration")
    begin = time.monotonic()
    publish_at = begin
    env = agent = current = None
    while time.monotonic() < deadline:
        start = time.monotonic()
        elapsed = base + start - begin
        if elapsed >= args.budget:
            break
        stage = (curriculum.stage(elapsed, args.block_seconds) if curriculum
                 else success.stage())
        name, toys, seed = stage
        if stage != current:
            if env is not None:
                env.close()
                env = legs = teacher = None
                gc.collect()
            cfg = env_cfg(
                limit_n=args.limit_n, seed=seed, toys=toys, dr_profile=args.dr_profile,
                gait=gait, continue_on_contact=args.continue_on_contact,
            )
            if curriculum:
                cfg.actions["legs"].mixed_start = False
            cfg.scene.num_envs = args.num_envs
            cfg.seed = seed
            env = ManagerBasedRlEnv(cfg, device=device)
            legs = env.action_manager.get_term("legs")
            legs.task.reward_profile = args.reward_profile
            if agent is None:
                agent = GuidedLearner(legs.task, device)
                if initial:
                    init_from(agent, legs, initial)
                    initial = None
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
        if curriculum:
            legs.task.contact_cost_scale = penalty_scale(elapsed, args.budget)
            agent.teacher_weight = 16.0 if elapsed < args.budget * 0.2 else 8.0
            actor_lr = 3e-5 if elapsed < 0.55 * args.budget else 1e-5
        else:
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
            teacher.blocked.masked_fill_(reset, False)
            teacher.raise_by.masked_fill_(reset, 0.)
            teacher.target_xy.masked_fill_(reset[..., None], float("nan"))
        batch, info = stack(rows), stack(infos)
        metrics = statistics(legs.task, batch, info)
        if curriculum:
            summary, episodes = record_episodes(
                args.out, batch, info, iteration=iteration + 1, seed=seed, toys=toys,
                stage=name, limit_n=args.limit_n, gait=gait,
            )
            curriculum.observe(episodes)
            metrics.update(
                **summary, **curriculum.metrics(), continue_on_contact=True,
                contact_cost_scale=legs.task.contact_cost_scale, init_iteration=init_iteration,
            )
        else:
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
            actor_input_dim=agent.policy.net[0].in_features,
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
                    **({"strict_course": asdict(success)} if success else {}),
                    continue_on_contact=args.continue_on_contact,
                    block_seconds=args.block_seconds,
                    contact_curriculum=asdict(curriculum) if curriculum else None,
                    init_iteration=init_iteration,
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
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path)
    source.add_argument("--init-from", type=Path, help="Start a new continuing course with TGI32 cat actor, WM and FPM")
    parser.add_argument("--continue-on-contact", action="store_true",
                        help="Measure contacts without terminating and promote using whole episodes")
    parser.add_argument("--limit-n", type=float, default=DEFAULT_LIMIT_N)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--rollout", type=int, default=40)
    parser.add_argument("--block-seconds", type=int, default=600,
                        help="Minimum seconds per continuing layout, ignored for strict training")
    parser.add_argument("--success-episodes", type=int,
                        help="Start-line episodes per strict layout (default: max(128, 2 * num_envs))")
    parser.add_argument("--sync-seconds", type=int, default=300)
    parser.add_argument("--gait", choices=GAITS, help="Fresh cat training defaults to cat-smooth (9x9). Evaluation and resume infer the checkpoint gait.")
    parser.add_argument("--reward-profile", choices=("legacy", DEFAULT_REWARD), default=DEFAULT_REWARD)
    add_option(parser)
    args = parser.parse_args()
    if args.success_episodes is not None and args.success_episodes < 1:
        parser.error("--success-episodes must be positive")
    if args.continue_on_contact and args.success_episodes is not None:
        parser.error("--success-episodes applies only to strict training")
    if args.init_from and not args.continue_on_contact:
        parser.error("--init-from requires --continue-on-contact")
    if args.continue_on_contact:
        if args.gait == "trot" or args.reward_profile != DEFAULT_REWARD:
            parser.error("--continue-on-contact training requires cat or cat-smooth and --reward-profile stable-progress")
    if (
        not 0 < args.seconds <= args.budget <= 86400
        or min(args.num_envs, args.rollout, args.block_seconds, args.sync_seconds) < 1
    ):
        parser.error("Use positive counts and 0 < seconds <= budget <= 86400")
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / name).exists() for name in ("progress.json", "metrics.jsonl", "episodes.jsonl", "latest.pt", "dr_resolved.json")):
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
