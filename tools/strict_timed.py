"""Time-bounded TGI curricula with strict or continuing toy contacts."""

import argparse
import gc
import hashlib
import json
import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv

from qyro_t1.contacts import DEFAULT_LIMIT_N
from qyro_t1.guidance import Guidance
from qyro_t1.curriculum import ContactCurriculum, penalty_scale
from qyro_t1.episode_log import record_episodes
from qyro_t1.registry import env_cfg
from t1 import plan as planning, robot
from t1.domain import add_option, check_checkpoint, pack_checkpoint, write_manifest
from t1.learner import Learner
from t1.task import DEFAULT_REWARD, STABLE_PROGRESS, TROT_CLEARANCE
from t1.train import load, save, source_hash, stack, statistics
from tools.strict_course import CONTACT_MIGRATION, StrictCourse
from tools.timed_train import Publisher


class GuidedLearner(Learner):
    """Supervise the residual actor with terrain-aware IK only during training."""

    @contextmanager
    def timer(self, key):
        timing = getattr(self, "timing", None)
        if timing is None:
            yield
            return
        if self.device.type == "cuda":
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record(torch.cuda.current_stream(self.device))
            yield
            end.record(torch.cuda.current_stream(self.device))
            timing.setdefault(key, []).append((start, end))
        else:
            start = time.perf_counter()
            yield
            timing.setdefault(key, []).append(1e3 * (time.perf_counter() - start))

    def finish_timing(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        result = {name + "_ms": sum(a.elapsed_time(b) for a, b in pairs)
                  if self.device.type == "cuda" else sum(pairs) for name, pairs in self.timing.items()}
        self.timing = None
        return result

    def _step(self, name, loss):
        with self.timer(name + "_backward_step"):
            return super()._step(name, loss)

    def _update_world_model(self, batch):
        with self.timer("wm_update"):
            return super()._update_world_model(batch)

    def _update_footholds(self, batch, obs):
        with self.timer("fpm_update"):
            return super()._update_footholds(batch, obs)

    def _imagine(self, batch):
        with self.timer("imagine_forward"):
            loss, features, target, alive, stats = super()._imagine(batch)
        state, phase = batch["s"], batch["phase"]
        with torch.no_grad():
            obs = self.task.proprio(state, batch["prev_action"], phase)
            scans = batch.get("_scan")
            if scans is None:
                scans = self._scan(state, obs, self._plan(batch))
        error = (self.policy(obs, scans) - batch["teacher"]).square()
        if self.task.variant == "B":
            error = error.unflatten(-1, (4, 3))
        error = error.mean(-1)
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
        or task.get("gait", "trot") != "trot"
        or any(task[k] != legs.settings[k] for k in ("frequency", "speed", "lift", "duty"))
        or ck["learner"]["policy"]["extra_norm.mean"].numel() != 116
    ):
        raise ValueError("--init-from requires the 170D T1 trot policy and matching gait and damping")
    for key in ("policy", "wm", "fpm"):
        agent.models[key].load_state_dict(ck["learner"][key])


def train(args, pub, ck, deadline):
    device = args.device
    check_checkpoint(ck, args.dr_profile)
    torch.set_num_threads(2)
    torch.manual_seed(args.train_seed)
    config = dict(variant=args.variant, fixed_toys=args.fixed_toys, layout_seed=args.layout_seed,
                  train_seed=args.train_seed, env_seed=args.env_seed,
                  num_envs=args.num_envs, rollout=args.rollout, imagination_batch=args.imagination_batch)
    if ck and ck.get("experiment") != config:
        raise ValueError("Resume with the same variant, seeds, batch sizes, and layout settings")
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                           text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    gpu = torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu"
    metadata = dict(**config, git_sha=revision, device=device, gpu=gpu,
                    asset_sha256=hashlib.sha256(robot.MJCF_PATH.read_bytes()).hexdigest(),
                    joint_order=robot.JOINT_NAMES, control_hz=50, physics_hz=250,
                    action_scale=[0.20, 0.28, 0.32], wheel_kd=0.5, torch_version=str(torch.__version__),
                    command={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    (args.out / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    source, runner = source_hash(), digest(args.continue_on_contact)
    base = ck["record"]["run_s"] if ck else 0
    iteration = ck["iteration"] if ck else 0
    initial_iteration = iteration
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
        raise ValueError("Only a matching strict curriculum can be continued")
    curriculum = success = None
    initial = load(args.init_from, allow_planc=True) if args.init_from else None
    if initial:
        check_checkpoint(initial, args.dr_profile)
    if args.continue_on_contact:
        curriculum = ContactCurriculum(**ck["contact_curriculum"]) if ck else ContactCurriculum()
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
        if args.fixed_toys is not None:
            stage = (f"fixed-{args.fixed_toys}", args.fixed_toys, args.layout_seed)
        else:
            name, toys, seed = (curriculum.stage(elapsed, args.block_seconds) if curriculum
                                else success.stage())
            stage = (name, toys, seed + args.layout_seed - 2000)
        name, toys, seed = stage
        if stage != current:
            if env is not None:
                env.close()
                env = legs = teacher = None
                gc.collect()
            cfg = env_cfg(
                limit_n=args.limit_n, seed=seed, toys=toys, dr_profile=args.dr_profile,
                continue_on_contact=args.continue_on_contact,
            )
            if curriculum:
                cfg.actions["legs"].mixed_start = False
            if args.variant != "A":
                # This trainer consumes transition tensors directly. No need to
                # run two extra, unused manager scans on each solver step.
                cfg.observations = {}
            cfg.scene.num_envs = args.num_envs
            cfg.seed = seed if args.env_seed is None else args.env_seed
            env = ManagerBasedRlEnv(cfg, device=device)
            legs = env.action_manager.get_term("legs")
            legs.set_variant(args.variant)
            legs.task.reward_profile = args.reward_profile
            if agent is None:
                torch.manual_seed(args.train_seed)
                agent = GuidedLearner(legs.task, device)
                agent.policy_batch = args.imagination_batch
                torch.manual_seed(cfg.seed)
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
            teacher = Guidance(legs.task, args.num_envs) if args.variant != "B" else None
            env.reset()
            write_manifest(args.out, env, args.dr_profile, seed, toys, stage=name)
            current = stage
        if curriculum:
            legs.task.contact_cost_scale = penalty_scale(elapsed, args.budget)
            agent.teacher_weight = 16.0 if elapsed < args.budget * 0.2 else 8.0
            actor_lr = 3e-5 if elapsed < 0.55 * args.budget else 1e-5
        elif args.fixed_toys is not None:
            agent.teacher_weight = 16.0 if toys < 64 else 8.0
            actor_lr = 3e-5 if toys < 112 else 1e-5
        else:
            agent.teacher_weight, actor_lr = success.training_params()
        for group in agent.optimizers["policy"].param_groups:
            group["lr"] = actor_lr
        rows, infos = [], []
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        agent.timing = {}
        iter_start = time.monotonic()
        for _ in range(args.rollout):
            state = legs.state()
            plan = legs.decision(state)
            if plan is None:
                guide = teacher.act(state, legs.phase)
                guide_valid = ~teacher.blocked.any(-1)
            else:
                guide, guide_valid = planning.teacher(legs.task, state, legs.phase, plan)
            action = agent.act(state, legs.prev, legs.phase, plan)
            with wp.ScopedDevice(device):
                env.step(action + 0.05 * torch.randn_like(action))
            rows.append(dict(legs.transition, teacher=guide, teacher_valid=guide_valid))
            infos.append(legs.info)
            if teacher is None:
                continue
            reset = legs.transition["done"][:, None]
            teacher.start.masked_fill_(reset[..., None], 0)
            teacher.offset.masked_fill_(reset[..., None], 0)
            teacher.last.masked_fill_(reset, True)
            teacher.blocked.masked_fill_(reset, False)
            teacher.target_xy.masked_fill_(reset[..., None], float("nan"))
        batch, info = stack(rows), stack(infos)
        metrics = statistics(legs.task, batch, info)
        if args.variant == "B":
            td = info["plan_touchdown"]
            xy = legs.task.feet(batch["next_s"])[..., :2]
            err = (xy - batch["plan_goal_w"][..., :2]).norm(dim=-1)[td]
            metrics.update(
                plan_landings=int(td.sum()), plan_missed=int(info["plan_missed"].sum()),
                plan_early=int(info["plan_early"].sum()), plan_late=int(info["plan_late"].sum()),
                plan_error_p95_cm=100*float(torch.quantile(err, 0.95)) if err.numel() else None,
                teacher_valid_rate=float(batch["teacher_valid"].float().mean()),
                teacher_saturation=float((batch["teacher"].abs() >= 1).float().mean()),
            )
        if curriculum:
            summary, episodes = record_episodes(
                args.out, batch, info, iteration=iteration + 1, seed=seed, toys=toys,
                stage=name, limit_n=args.limit_n,
            )
            curriculum.observe(episodes)
            metrics.update(
                **summary, **curriculum.metrics(), continue_on_contact=True,
                contact_cost_scale=legs.task.contact_cost_scale, init_iteration=init_iteration,
            )
        elif args.fixed_toys is None:
            metrics.update(success.observe(batch, info))
        collected = time.monotonic()
        losses = agent.update(batch)
        durations = agent.finish_timing()
        iteration += 1
        now = time.monotonic()
        iter_s = now - iter_start
        record = dict(
            variant=args.variant, gpu=gpu, train_seed=args.train_seed, env_seed=cfg.seed,
            num_envs=args.num_envs, rollout=args.rollout,
            collect_and_stats_ms=1e3*(collected - iter_start), update_ms=1e3*(now - collected),
            iter_ms=1e3*iter_s, real_steps_per_s=args.num_envs*args.rollout/iter_s,
            imagined_steps_per_s=agent.policy_batch*agent.horizon/iter_s,
            peak_cuda_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.startswith("cuda") else None,
            index_fallback_calls=getattr(legs.task.toy_footprint, "fallback_calls", 0),
            **durations,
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
        reached_count = args.iters is not None and iteration - initial_iteration >= args.iters
        final = reached_count or now + max(1.0, iter_s) >= deadline or record["run_s"] >= args.budget
        if final or now >= publish_at:
            save(
                args.out,
                dict(
                    **pack_checkpoint(args.dr_profile),
                    experiment=config,
                    variant=args.variant,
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
    parser.add_argument("--variant", choices=("A", "A1", "B"), default="A")
    parser.add_argument("--fixed-toys", type=int, help="Pin one layout instead of running a curriculum")
    parser.add_argument("--layout-seed", type=int, default=2000)
    parser.add_argument("--env-seed", type=int, help="Defaults to each layout's seed")
    parser.add_argument("--train-seed", type=int, default=7)
    parser.add_argument("--iters", type=int, help="Cap additional updates in this invocation")
    parser.add_argument("--imagination-batch", type=int, default=2048, help="Keep 2048 except for smoke tests")
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--budget", type=float, default=86400)
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path)
    source.add_argument("--init-from", type=Path, help="Warm start only the 170D actor, WM and FPM")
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
    parser.add_argument("--reward-profile", choices=("legacy", STABLE_PROGRESS, DEFAULT_REWARD), default=DEFAULT_REWARD)
    add_option(parser)
    args = parser.parse_args()
    if args.imagination_batch <= 0 or (args.iters is not None and args.iters <= 0):
        parser.error("Use positive --iters and --imagination-batch")
    if args.fixed_toys is not None and (not 0 <= args.fixed_toys <= 128 or args.success_episodes is not None):
        parser.error("Choose a fixed count in [0,128] without --success-episodes")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Check the driver and GPU PyTorch build.")
    if args.success_episodes is not None and args.success_episodes < 1:
        parser.error("--success-episodes must be positive")
    if args.continue_on_contact and args.success_episodes is not None:
        parser.error("--success-episodes applies only to strict training")
    if args.continue_on_contact and args.reward_profile != TROT_CLEARANCE:
        parser.error("--continue-on-contact training requires --reward-profile trot-clearance")
    if (
        not 0 < args.seconds <= args.budget <= 86400
        or min(args.num_envs, args.rollout, args.block_seconds, args.sync_seconds) < 1
    ):
        parser.error("Use positive counts and 0 < seconds <= budget <= 86400")
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / name).exists() for name in ("progress.json", "metrics.jsonl", "episodes.jsonl", "latest.pt", "dr_resolved.json")):
        raise FileExistsError("Use a fresh output directory")
    ck = load(args.resume, allow_planc=True) if args.resume else None
    pub = Publisher(args.out, ck["iteration"] if ck else 0)
    try:
        train(args, pub, ck, time.monotonic() + args.seconds)
    except BaseException as exc:
        pub.progress("error", error=str(exc)[:500])
        raise


if __name__ == "__main__":
    main()
