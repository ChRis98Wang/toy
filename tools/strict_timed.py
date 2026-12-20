"""Time-bounded strict TGI curriculum. Weight transfer is separate from exact resume."""

import argparse
import gc
import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv

from qyro_t1.contacts import DEFAULT_LIMIT_N
from qyro_t1.registry import env_cfg
from qyro_t1.runner import add_toy_risk_option, check_toy_risk
from t1 import waypoints
from t1.domain import add_option, check_checkpoint, pack_checkpoint, write_manifest
from t1.foot_scan import FOOT_SCAN_DIM
from t1.gait_cost import TrainingSchedule
from t1.learner import PROPRIO_DIM, WHEEL_WM_VERSION, Learner
from t1.timing import StepTimer
from t1.actor_graph import schedule_inputs, timed_defaults
from t1.compile_utils import compile_report
from t1.warmup import TrainingPhases, Warmup
from t1.task import DEFAULT_REWARD, STABLE_PROGRESS
from t1.train import load, save, source_hash, stack, statistics
from t1.world_reference import CONTRACT
from tools.graph_resume import graph_resume
from tools.strict_course import StrictCourse
from tools.timed_train import Publisher


def digest(continuing=False):
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for file in [Path(__file__), *sorted((root / "qyro_t1").glob("*.py"))]:
        h.update(file.name.encode() + b"\0" + file.read_bytes())
    if not continuing:
        h.update((root / "tools/strict_course.py").read_bytes())
    return h.hexdigest()


def init_from(agent, legs, ck):
    """Transfer the shared networks only. Keep fresh value, risk and optimizer states."""
    state, task = ck["learner"], ck["task"]
    if state.get("action_contract") != CONTRACT:
        raise ValueError("--init-from requires a world IK waypoint checkpoint")
    if (
        ck["hidden"] != 1024 or ck["wheel_kd"] != legs.kd
        or task.get("gait", "trot") != legs.settings.get("gait", "trot")
        or any(task[k] != legs.settings[k] for k in ("frequency", "duty", "speed", "lift"))
        or state["policy"]["obs_norm.mean"].numel() != PROPRIO_DIM
        or state["policy"]["extra_norm.mean"].numel() != FOOT_SCAN_DIM + 16
    ):
        raise ValueError("--init-from requires a 396D policy with matching gait and damping")
    version = state.get("wheel_wm_version")
    if version not in (None, WHEEL_WM_VERSION):
        raise ValueError("Unknown --init-from wheel WM version")
    for key in (("policy", "wm", "fpm") if version is not None else ("policy", "fpm")):
        agent.models[key].load_state_dict(state[key])
    return version is not None


def train(args, pub, ck, deadline):
    device = args.device
    check_checkpoint(ck, args.dr_profile)
    if ck and ck.get("waypoint_mode", "straight") != args.waypoint_mode:
        raise ValueError("Resume requires the original waypoint mode")
    check_toy_risk(args.toy_risk, args.reward_profile, args.limit_n, ck)
    torch.set_num_threads(2)
    torch.manual_seed(7)
    source, runner = source_hash(), digest()
    same_code = ck and ck.get("source") == source and ck.get("runner") == runner
    if ck and (
        (not same_code and not graph_resume(ck, runner))
        or ck["learner"].get("wheel_wm_version") != WHEEL_WM_VERSION
        or "run_s" not in ck["record"]
        or ck.get("toy_limit_n") != args.limit_n
        or ck.get("budget_s") != args.budget
        or ck["record"].get("reward_profile", "legacy") != args.reward_profile
    ):
        raise ValueError("Only a matching strict curriculum can be continued")
    base = ck["record"]["run_s"] if ck else 0
    iteration = ck["iteration"] if ck else 0
    warmup = Warmup.resolve(args, ck)
    phases = TrainingPhases(warmup)
    init_wm_transferred = (ck or {}).get("init_wm_transferred", False)
    success = StrictCourse.restore(ck, args.success_episodes, args.num_envs)
    initial = load(args.init_from) if args.init_from else None
    check_checkpoint(initial, args.dr_profile)
    init_iteration = initial["iteration"] if initial else (ck or {}).get("init_iteration")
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
        next_it = iteration + 1
        warming = next_it <= warmup.wm_only_iters
        # Discard unfinished mixed-start episodes when the formal course starts.
        scene = stage, warming
        reset = scene != current
        if reset:
            if env is not None:
                agent.actor_graph.reset()
                env.close()
                env = legs = None
                gc.collect()
            cfg = env_cfg(collect_only=True, limit_n=args.limit_n, seed=seed, toys=toys, dr_profile=args.dr_profile, waypoint_mode=args.waypoint_mode)
            cfg.actions["legs"].interior_probability = .65 if warming else 1.0 - args.start_line_probability
            cfg.scene.num_envs = args.num_envs
            cfg.seed = seed
            env = ManagerBasedRlEnv(cfg, device=device)
            legs = env.action_manager.get_term("legs")
            legs.task.reward_profile = args.reward_profile
            if agent is None:
                agent = Learner(legs.task, device)
                agent.configure_toy_risk(args.toy_risk)
                if initial:
                    init_wm_transferred = init_from(agent, legs, initial)
                    initial = None
                if ck:
                    agent.load_state_dict(ck["learner"])
                    torch.set_rng_state(ck["rng"])
                    if device.startswith("cuda") and ck["cuda_rng"] is not None:
                        torch.cuda.set_rng_state(ck["cuda_rng"], device)
            else:
                agent.task = legs.task
            legs.agent = agent
            env.reset()
            write_manifest(args.out, env, args.dr_profile, seed, toys, stage=name)
            current = scene
        # Sample at phase handovers and at regular intervals. Exclude scene creation.
        sample_time = next_it in (1, warmup.wm_only_iters + 1, warmup.fpm_bootstrap + 1) or next_it % 25 == 0
        agent.timing = StepTimer(device) if sample_time else None
        prefill = phases.begin(agent, next_it, reset=reset)
        # Re-apply on every update, including the first after rebuilding a layout.
        schedule = TrainingSchedule.for_update(max(1, warmup.policy_iteration(next_it)))
        legs.task.schedule = schedule
        actor_lr = 0. if warming else success.actor_lr()
        if agent.device.type == "cuda":
            schedule_inputs(legs.task, agent.device)
        for group in agent.optimizers["policy"].param_groups:
            group["lr"] = actor_lr
        rows, infos = [], []
        for _ in range(args.rollout + prefill):
            state = legs.policy_state()
            action = agent.act(state, legs.prev, legs.phase, legs.held,
                               route=legs.route, remaining=legs.remaining, noise_std=.10 if warming else .05)
            env.step(action)
            rows.append(legs.transition)
            infos.append(legs.info)
        batch, info = stack(rows), stack(infos)
        if agent.timing:
            agent.timing.mark("collect")
        metrics = statistics(legs.task, batch, info)
        if warming:
            metrics.update(strict_decision="warmup", warmup_episodes=int(batch["done"].sum()))
        else:
            metrics.update(success.observe(batch, info, allow_demote=schedule.allow_demote))
        if agent.timing:
            agent.timing.mark("metrics")
        losses = phases.update(agent, batch)
        if agent.timing:
            metrics.update(agent.timing.report())
            metrics.update(compile_report())
            agent.timing = None
        iteration += 1
        now = time.monotonic()
        record = dict(
            iteration=iteration,
            init_iteration=init_iteration,
            init_wm_transferred=init_wm_transferred,
            steps=args.num_envs * len(rows),
            stage=name,
            toys=toys,
            seed=seed,
            actor_lr=actor_lr,
            start_line_probability=args.start_line_probability,
            applied_start_line_probability=.35 if warming else args.start_line_probability,
            source=source,
            runner=runner,
            elapsed_s=round(now - start, 3),
            steps_per_s=round(args.num_envs * len(rows) / max(now - start, 1e-6), 1),
            num_envs=args.num_envs, rollout=args.rollout, wm_batch=agent.wm_batch,
            configured_imagination_batch=agent.policy_batch,
            configured_microbatch=agent.imagination_microbatch,
            net_precision=agent.net_precision, actor_graph=agent.actor_graph.status,
            graph_captures=agent.actor_graph.captures, graph_replays=agent.actor_graph.replays,
            compile_requested=torch.device(device).type == "cuda" and os.getenv("TOY_COMPILE") == "1",
            fused_wm=torch.device(device).type == "cuda" and os.environ.get("TOY_FUSED_WM", "1") != "0",
            run_s=round(base + now - begin, 3),
            action_contract=CONTRACT,
            dr_profile=args.dr_profile, waypoint_mode=args.waypoint_mode,
            reward_profile=legs.task.reward_profile,
            toy_risk=agent.toy_risk_mode,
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
        boundary = iteration in (warmup.wm_only_iters, warmup.wm_only_iters + 1,
                                 warmup.fpm_bootstrap, warmup.fpm_bootstrap + 1)
        snapshot = iteration == args.snapshot_at
        if final or boundary or snapshot or now >= publish_at:
            save(
                args.out,
                dict(
                    **pack_checkpoint(args.dr_profile),
                    waypoint_mode=args.waypoint_mode,
                    format="qyro_t1_tgi_v1",
                    task=legs.settings,
                    hidden=1024,
                    toy_limit_n=args.limit_n,
                    learner=agent.state_dict(),
                    iteration=iteration,
                    init_iteration=init_iteration,
                    wheel_kd=legs.kd,
                    rng=torch.get_rng_state(),
                    budget_s=args.budget, warmup=asdict(warmup),
                    init_wm_transferred=init_wm_transferred,
                    strict_course=asdict(success),
                    cuda_rng=torch.cuda.get_rng_state(device)
                    if device.startswith("cuda")
                    else None,
                    source=source,
                    runner=runner,
                    record=record,
                ),
            )
            if snapshot:
                # latest.pt is atomically replaced on future updates.
                target = args.out / f"iteration-{iteration}.pt"
                tmp = target.with_suffix(".tmp")
                shutil.copyfile(args.out / "latest.pt", tmp)
                tmp.replace(target)
            pub.publish(record, final)
            print(line, flush=True)
            publish_at = now + args.sync_seconds
        elif not warming and metrics.get("strict_decision", "collect") != "collect":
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
    source.add_argument("--init-from", type=Path, help="Transfer matching actor and FPM, plus compatible wheel WM only")
    parser.add_argument("--limit-n", type=float, default=DEFAULT_LIMIT_N)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, help="CUDA default 2048, CPU default 64")
    parser.add_argument("--rollout", type=int, default=40)
    parser.add_argument("--block-seconds", type=int, default=600,
                        help="Ignored for strict training, retained for compatibility")
    parser.add_argument("--success-episodes", type=int,
                        help="Start-line episodes per strict layout (default: max(128, 2 * num_envs))")
    parser.add_argument("--sync-seconds", type=int, default=300)
    parser.add_argument("--reward-profile", choices=("legacy", STABLE_PROGRESS, DEFAULT_REWARD), default=DEFAULT_REWARD)
    Warmup.add_options(parser)
    add_toy_risk_option(parser)
    add_option(parser)
    waypoints.add_option(parser)
    parser.add_argument("--start-line-probability", type=float, help="Probability of a start-line reset after WM warm-up. Strict scoring always uses full runs.")
    parser.add_argument("--snapshot-at", type=int, help="Keep a standalone checkpoint at this update")
    args = parser.parse_args()
    if args.snapshot_at is not None and args.snapshot_at < 1:
        parser.error("--snapshot-at must be positive")
    cuda = torch.device(args.device).type == "cuda"
    if args.num_envs is None:
        args.num_envs = int(os.getenv("NUM_ENVS", "2048" if cuda else "64"))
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
    saved = ck["record"].get("start_line_probability", .35) if ck else .35
    value = saved if args.start_line_probability is None else args.start_line_probability
    if not 0 < value <= 1 or (ck and value != saved):
        parser.error("Invalid --start-line-probability or mismatch with checkpoint")
    args.start_line_probability = value
    pub = Publisher(args.out, ck["iteration"] if ck else 0)
    try:
        with timed_defaults(cuda):
            train(args, pub, ck, time.monotonic() + args.seconds)
    except BaseException as exc:
        pub.progress("error", error=str(exc)[:500])
        raise


if __name__ == "__main__":
    main()
