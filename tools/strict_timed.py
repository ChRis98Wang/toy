"""Time-bounded TGI curricula with strict or continuing toy contacts."""

import argparse
import gc
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch


from qyro_t1 import lab_tasks
from qyro_t1.contacts import DEFAULT_LIMIT_N
from qyro_t1.curriculum import ContactCurriculum, penalty_scale
from qyro_t1.episode_log import record_episodes

from qyro_t1.runner import add_toy_risk_option, check_toy_risk
from t1 import waypoints
from t1.domain import add_option, check_checkpoint, pack_checkpoint, write_manifest
from t1.exploration import EXPLORATION_RHO, EXPLORATION_STD, advance_exploration
from t1.gait_cost import TrainingSchedule
from t1.learner import PROPRIO_DIM, WHEEL_WM_VERSION, Learner
from t1.task import ACTION_CONTRACT, DEFAULT_REWARD, STABLE_PROGRESS, TROT_CLEARANCE
from t1.timing import StepTimer
from t1.actor_graph import resolve_lab_graph, schedule_inputs, timed_defaults
from t1.compile_utils import compile_report
from t1.warmup import TrainingPhases, Warmup
from t1.train import load, save, source_hash, stack, statistics
from tools.graph_resume import graph_resume
from tools.strict_course import CONTACT_MIGRATION, StrictCourse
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
    """Keep Actor and FPM across the WM change. Never import old single-contact dynamics."""
    if ck["learner"].get("action_contract") != ACTION_CONTRACT:
        raise ValueError("--init-from needs an existing direct_joint_v1 waypoint checkpoint")
    task = ck["task"]
    gait = legs.settings.get("gait", "trot")
    if (
        ck["wheel_kd"] != legs.kd
        or task.get("gait", "trot") != gait or ck["learner"].get("gait", "trot") != gait
        or any(task[k] != legs.settings[k] for k in ("frequency", "speed", "lift", "duty"))
        or ck["learner"]["policy"]["obs_norm.mean"].numel() != PROPRIO_DIM
        or ck["learner"]["policy"]["extra_norm.mean"].numel() != agent.policy.extra_norm.mean.numel()
    ):
        raise ValueError("--init-from requires a matching 388D T1 policy and matching gait and damping")
    version = ck["learner"].get("wheel_wm_version")
    if version is not None and version != WHEEL_WM_VERSION:
        raise ValueError("Unknown wheel WM version for --init-from")
    # Actor/FPM widths are fixed across both versions. Only WM depends on hidden.
    if version is not None and ck["hidden"] != 1024:
        raise ValueError("--init-from needs a matching 1024-wide wheel WM")
    keys = ("policy", "fpm") if version is None else ("policy", "fpm", "wm")
    for key in keys:
        agent.models[key].load_state_dict(ck["learner"][key])
    return "wm" in keys


def train(args, pub, ck, deadline):
    device = args.device
    if ck and ck.get("backend","mjlab")!=args.backend:
        raise ValueError("Do not resume across simulation backends")
    check_toy_risk(args.toy_risk, args.reward_profile, args.limit_n, ck, continuing=args.continue_on_contact)
    check_checkpoint(ck, args.dr_profile)
    if ck and ck.get("waypoint_mode", "straight") != args.waypoint_mode:
        raise ValueError("Resume requires the original waypoint mode")
    torch.set_num_threads(2)
    torch.manual_seed(7)
    source, runner = source_hash(), digest(args.continue_on_contact)
    base = ck["record"]["run_s"] if ck else 0
    iteration = ck["iteration"] if ck else 0
    same_code = ck and ck.get("source") == source and (
        ck.get("runner") == runner or (
            args.continue_on_contact and (ck.get("runner"), runner) == CONTACT_MIGRATION
        )
    )
    if ck and (
        (not same_code and not graph_resume(ck, runner))
        or ck["learner"].get("wheel_wm_version") != WHEEL_WM_VERSION
        or ck.get("continue_on_contact", False) != args.continue_on_contact
        or (args.continue_on_contact and ck.get("block_seconds") != args.block_seconds)
        or ck.get("toy_limit_n") != args.limit_n
        or ck.get("budget_s") != args.budget
        or ck["record"].get("reward_profile", "legacy") != args.reward_profile
    ):
        raise ValueError("--resume requires the same wheel WM, source, course and budget. Use --init-from to transfer a matching policy.")
    warmup = Warmup.resolve(args, ck)
    phases = TrainingPhases(warmup)
    warmup_s = ck["record"]["warmup_s"] if ck else 0.
    curriculum = success = None
    initial = None
    if args.continue_on_contact:
        curriculum = ContactCurriculum.restore(
            ck["contact_curriculum"] if ck else None, args.contact_course,
        )
        if args.init_from:
            initial = load(args.init_from, expected_gait=args.gait)
            check_checkpoint(initial, args.dr_profile)
    else:
        success = StrictCourse.restore(ck, args.success_episodes, args.num_envs)
    init_iteration = initial["iteration"] if initial else (ck or {}).get("init_iteration")
    init_wm_transferred = (ck or {}).get("init_wm_transferred", False)
    begin = time.monotonic()
    publish_at = begin
    env = agent = current = None
    while time.monotonic() < deadline:
        start = time.monotonic()
        elapsed = base + start - begin
        if elapsed >= args.budget:
            break
        stage = curriculum.current() if curriculum else success.stage()
        name, toys, seed = stage
        next_it = iteration + 1
        warming = next_it <= warmup.wm_only_iters
        policy_it = warmup.policy_iteration(next_it)
        # A fresh environment prevents partially completed mixed-start episodes
        # and their auto-reset state from entering the first scored layout.
        scene = (stage, warming)
        reset = scene != current
        if reset:
            if env is not None:
                agent.actor_graph.reset()
                env.close()
                env = legs = None
                gc.collect()
            if args.backend == "isaaclab":
                from qyro_t1.lab_env import LabEnv
                env = LabEnv(args, seed, toys, warming)
            else:
                from mjlab.envs import ManagerBasedRlEnv
                from qyro_t1.registry import env_cfg
                cfg = env_cfg(
                    collect_only=True,
                    limit_n=args.limit_n, seed=seed, toys=toys, dr_profile=args.dr_profile, waypoint_mode=args.waypoint_mode,
                    continue_on_contact=args.continue_on_contact,
                )
                if curriculum:
                    cfg.actions["legs"].mixed_start = warming
                cfg.scene.num_envs = args.num_envs
                cfg.seed = seed
                env = ManagerBasedRlEnv(cfg, device=device)
            legs = env.action_manager.get_term("legs")
            legs.task.reward_profile = args.reward_profile
            if agent is None:
                agent = Learner(legs.task, device)
                agent.actor_graph.required = args.lab_graph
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
            # The noise belongs to each live simulation, across rollout boundaries.
            noise = EXPLORATION_STD * torch.randn_like(legs.prev) if curriculum and not warming else None
            write_manifest(args.out, env, args.dr_profile, seed, toys, stage=name)
            current = scene
        # Sample at phase handovers and at regular intervals. Exclude scene creation.
        sample_time = next_it in (1, warmup.wm_only_iters + 1, warmup.fpm_bootstrap + 1) or next_it % 25 == 0
        agent.timing = StepTimer(device) if sample_time else None
        prefill = phases.begin(agent, next_it, reset=reset)
        policy_elapsed = 0. if warming else max(0., elapsed - warmup_s)
        policy_budget = max(1., args.budget - warmup_s)
        if curriculum:
            schedule = TrainingSchedule.for_update(max(1, policy_it))
            legs.task.schedule = schedule
            legs.task.contact_cost_scale = penalty_scale(policy_elapsed, policy_budget)
            actor_lr = 3e-5 if policy_elapsed < 0.55 * policy_budget else 1e-5
        else:
            actor_lr = success.actor_lr()
        if warming:
            actor_lr = 0.
        if agent.device.type == "cuda":
            schedule_inputs(legs.task, agent.device)
        for group in agent.optimizers["policy"].param_groups:
            group["lr"] = actor_lr
        physics_before = getattr(env.sim, "replays", 0)
        actor_before = agent.actor_graph.replays
        rows, infos = [], []
        for _ in range(args.rollout + prefill):
            state = legs.policy_state()
            if noise is None:
                action = agent.act(state, legs.prev, legs.phase, route=legs.route, remaining=legs.remaining, noise_std=.10 if warming else .05)
            else:
                action = agent.act(state, legs.prev, legs.phase, route=legs.route, remaining=legs.remaining, noise=noise)
            env.step(action)
            if noise is not None:
                noise = advance_exploration(noise, legs.transition["done"])
            rows.append(legs.transition)
            infos.append(legs.info)
        physics_replays = getattr(env.sim, "replays", 0) - physics_before
        if args.lab_graph:
            eager_ticks = env.sim.graph_warmup_ticks if reset else 0
            expected = max(0, len(rows) * env.cfg.decimation - eager_ticks)
            if physics_replays != expected:
                raise RuntimeError(f"Expected {expected} physics graph replays, got {physics_replays}")
        batch, info = stack(rows), stack(infos)
        if agent.timing:
            agent.timing.mark("collect")
        metrics = statistics(legs.task, batch, info)
        if curriculum:
            summary = {}
            if not warming:
                summary, episodes = record_episodes(
                    args.out, batch, info, iteration=next_it, seed=seed, toys=toys,
                    stage=name, limit_n=args.limit_n,
                )
                curriculum.observe(episodes)
            metrics.update(
                **summary, continue_on_contact=True,
                forward_start=legs.task.forward_start, exploration_rho=0. if warming else EXPLORATION_RHO,
                exploration_std=.10 if warming else EXPLORATION_STD,
                contact_cost_scale=legs.task.contact_cost_scale, init_iteration=init_iteration,
                init_wm_transferred=init_wm_transferred,
                gait_cost_scale=schedule.gait, target_window_scale=schedule.target,
                approach_cost_scale=schedule.approach, wheel_cost_scale=schedule.wheel,
            )
        elif not warming:
            metrics.update(success.observe(batch, info))
        if agent.timing:
            agent.timing.mark("metrics")
        losses = phases.update(agent, batch)
        if agent.timing:
            metrics.update(agent.timing.report())
            metrics.update(compile_report())
            agent.timing = None
        iteration += 1
        now = time.monotonic()
        run_s = base + now - begin
        if warming:
            warmup_s = run_s
            metrics.update(warmup_episodes=int(batch["done"].sum()))
            if curriculum:
                metrics.update(**curriculum.metrics(), block_decision="warmup", block_elapsed_s=0.,
                               block_demote_guard=True, block_next_toys=toys)
        elif curriculum:
            metrics.update(curriculum.finish_rollout(
                run_s - warmup_s, args.block_seconds, allow_demote=schedule.allow_demote,
            ))
        record = dict(
            iteration=iteration,
            steps=args.num_envs * len(rows),
            stage=name,
            toys=toys,
            seed=seed,
            actor_lr=actor_lr,
            source=source,
            runner=runner,
            backend=args.backend, lab_task=args.lab_task, lab_graph_requested=args.lab_graph,
            physics_graph_replays=getattr(env.sim, "replays", 0),
            physics_replays_this_iter=physics_replays,
            actor_replays_this_iter=agent.actor_graph.replays - actor_before,
            elapsed_s=round(now - start, 3),
            steps_per_s=round(args.num_envs * len(rows) / max(now - start, 1e-6), 1),
            num_envs=args.num_envs, rollout=args.rollout, wm_batch=agent.wm_batch,
            configured_imagination_batch=agent.policy_batch,
            configured_microbatch=agent.imagination_microbatch,
            net_precision=agent.net_precision, actor_graph=agent.actor_graph.status,
            graph_captures=agent.actor_graph.captures, graph_replays=agent.actor_graph.replays,
            compile_requested=torch.device(device).type == "cuda" and os.getenv("TOY_COMPILE") == "1",
            fused_wm=torch.device(device).type == "cuda" and os.environ.get("TOY_FUSED_WM", "1") != "0",
            run_s=round(run_s, 3), warmup_s=round(warmup_s, 3), policy_s=round(run_s - warmup_s, 3),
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
        if args.max_iters and iteration - (ck["iteration"] if ck else 0) >= args.max_iters:
            final = True
        boundary = iteration in (warmup.wm_only_iters, warmup.wm_only_iters + 1,
                                 warmup.fpm_bootstrap, warmup.fpm_bootstrap + 1)
        if final or boundary or now >= publish_at:
            save(
                args.out,
                dict(
                    **pack_checkpoint(args.dr_profile),
                    waypoint_mode=args.waypoint_mode,
                    format="qyro_t1_tgi_v1", backend=args.backend, lab_task=args.lab_task,
                    task=legs.settings,
                    hidden=1024,
                    toy_limit_n=args.limit_n,
                    learner=agent.state_dict(),
                    iteration=iteration,
                    wheel_kd=legs.kd,
                    rng=torch.get_rng_state(),
                    budget_s=args.budget, warmup=asdict(warmup),
                    **({"strict_course": asdict(success)} if success else {}),
                    continue_on_contact=args.continue_on_contact,
                    block_seconds=args.block_seconds,
                    contact_curriculum=asdict(curriculum) if curriculum else None,
                    init_iteration=init_iteration,
                    init_wm_transferred=init_wm_transferred,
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
        elif not warming and metrics.get("strict_decision", metrics.get("block_decision", "collect")) != "collect":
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
    parser.add_argument("--max-iters", type=int, help="Optional update cap for a short simulation check")
    parser.add_argument("--backend", choices=("mjlab", "isaaclab"))
    parser.add_argument("--lab-task", choices=lab_tasks.TASKS,
                        help="Select Isaac Lab preset with fan waypoints and deploy DR by default")
    parser.add_argument("--lab-graph", action=argparse.BooleanOptionalAction, default=None,
                        help="Require physics and Actor graphs (default on Isaac Lab CUDA). "
                             "--no-lab-graph disables physics capture and relaxes Actor checks.")
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--budget", type=float, default=86400)
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path)
    source.add_argument("--init-from", type=Path,
                        help="Transfer matching Trot actor and FPM, plus the wheel WM only if compatible")
    parser.add_argument("--continue-on-contact", action="store_true",
                        help="Measure contacts without terminating and promote using whole episodes")
    parser.add_argument("--limit-n", type=float, default=DEFAULT_LIMIT_N)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, help="CUDA default 2048, CPU default 64")
    parser.add_argument("--rollout", type=int, default=40)
    parser.add_argument("--contact-course", choices=("classic", "progressive"),
                        help="Continuing gates (default: progressive, or restore from checkpoint)")
    parser.add_argument("--block-seconds", type=int, default=600,
                        help="Minimum seconds per continuing layout, ignored for strict training")
    parser.add_argument("--success-episodes", type=int,
                        help="Start-line episodes per strict layout (default: max(128, 2 * num_envs))")
    parser.add_argument("--sync-seconds", type=int, default=300)
    parser.add_argument("--reward-profile", choices=("legacy", STABLE_PROGRESS, DEFAULT_REWARD), default=DEFAULT_REWARD)
    Warmup.add_options(parser)
    add_toy_risk_option(parser)
    add_option(parser)
    waypoints.add_option(parser)
    parser.set_defaults(toy_risk=None, dr_profile=None, waypoint_mode=None)
    args = parser.parse_args()
    try:
        lab_tasks.configure(args)
    except ValueError as exc:
        parser.error(str(exc))
    cuda = torch.device(args.device).type == "cuda"
    if args.max_iters is not None and args.max_iters < 1:
        parser.error("--max-iters must be positive")
    try:
        args.lab_graph = resolve_lab_graph(args.backend, cuda, args.lab_graph)
    except ValueError as exc:
        parser.error(str(exc))
    if args.num_envs is None:
        args.num_envs = int(os.getenv("NUM_ENVS", "2048" if cuda else "64"))
    if args.continue_on_contact and args.toy_risk != "off":
        parser.error("--toy-risk requires strict training without --continue-on-contact")
    if args.success_episodes is not None and args.success_episodes < 1:
        parser.error("--success-episodes must be positive")
    if args.continue_on_contact and args.success_episodes is not None:
        parser.error("--success-episodes applies only to strict training")
    if args.contact_course and not args.continue_on_contact:
        parser.error("--contact-course requires --continue-on-contact")
    if args.init_from and not args.continue_on_contact:
        parser.error("--init-from requires --continue-on-contact")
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
    ck = load(args.resume, expected_gait=args.gait) if args.resume else None
    pub = Publisher(args.out, ck["iteration"] if ck else 0)
    try:
        with timed_defaults(cuda):
            deadline = time.monotonic() + args.seconds
            if cuda and args.backend == "isaaclab":
                # Warp capture requires a non-default stream. Keep Torch on it too.
                import warp as wp

                wp.init()
                with torch.cuda.device(args.device):
                    parent = torch.cuda.current_stream()
                    stream = torch.cuda.Stream()
                    stream.wait_stream(parent)
                    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
                        train(args, pub, ck, deadline)
                        stream.synchronize()
            else:
                train(args, pub, ck, deadline)
    except BaseException as exc:
        pub.progress("error", error=str(exc)[:500])
        raise


if __name__ == "__main__":
    main()
