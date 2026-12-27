"""Time-bounded TGI curricula with strict or continuing toy contacts."""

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

from qyro_t1.contacts import DEFAULT_LIMIT_N
from qyro_t1.curriculum import ContactCurriculum, penalty_scale
from qyro_t1.episode_log import record_episodes
from t1 import waypoints
from t1.domain import add_option, check_checkpoint, pack_checkpoint, write_manifest
from t1.course import scene_shapes
from t1.gait import GAITS, TEACHER_CLOCKS, teacher_clock_matches, gait_key
from t1.gait_cost import TrainingSchedule
from t1.timing import StepTimer
from t1.actor_graph import lab_microbatch, resolve_lab_graph, schedule_inputs, timed_defaults
from t1.physics_wm import MODES, VERSION as PHYSICS_VERSION
from t1.physics_context import PHYSICS_DIM
from t1.compile_utils import compile_report
from t1.warmup import TrainingPhases, Warmup
from tools import cat_diagnostics, waypoint_trial
from tools.graph_resume import graph_resume, lab_scene_resume
from tools.strict_course import CONTACT_MIGRATION, StrictCourse
from tools.timed_train import Publisher


# Keep --help and preset validation independent of the private robot XML.
LAB_TASK = "cat-waypoint-risk"
DEFAULT_REWARD = "stable-progress"


def load(path):
    from t1.train import load as load_checkpoint
    return load_checkpoint(path)


def prepare_backend(args):
    if args.lab_task and args.backend == "mjlab":
        raise ValueError("--lab-task requires --backend isaaclab")
    args.backend = args.backend or ("isaaclab" if args.lab_task else "mjlab")
    lab = args.backend == "isaaclab"
    if not lab and getattr(args, "contact_cone", None):
        raise ValueError("--contact-cone is available only on the Isaac Lab backend")
    if lab:
        required = waypoint_trial.PRECISION_TASKS.get(args.lab_task, "cat-smooth")
        if args.gait not in (None, required) or args.contact_course not in (None, "progressive"):
            raise ValueError(f"Lab task requires {required} and a progressive contact course")
        args.lab_task = args.lab_task or LAB_TASK
        args.gait = required
        args.continue_on_contact = True
        args.contact_course = "progressive"
    args.dr_profile = args.dr_profile or ("deploy" if lab else "off")
    args.waypoint_mode = args.waypoint_mode or ("fan" if lab else "straight")
    args.physics_wm = args.physics_wm or ("timed" if lab else "baseline")
    if args.lab_task in waypoint_trial.PRECISION_TASKS:
        waypoint_trial.lab_c_settings(args)
    if args.physics_wm != "baseline" and args.dr_profile != "deploy":
        raise ValueError("Physical WM features require --dr-profile deploy")
    if args.extend_from and (lab or args.physics_wm != "baseline"):
        raise ValueError("--extend-from requires the original mjlab baseline. Use --init-from instead.")
    args.lab_graph = resolve_lab_graph(args.backend, torch.device(args.device).type == "cuda", args.lab_graph)


def validate_resume(ck, args, contract):
    if ck.get("backend", "mjlab") != args.backend:
        raise ValueError("Cannot resume across simulation backends. Use --init-from for transfer.")
    if args.backend == "isaaclab" and ck.get("lab_task") != getattr(args, "lab_task", None):
        raise ValueError("Resume requires the saved --lab-task")
    if args.backend == "isaaclab" and (
        ck.get("record", {}).get("contact_cone", "pyramidal") != getattr(args, "contact_cone", "pyramidal")
    ):
        raise ValueError("Resume requires the original contact cone. Use --init-from for transfer.")
    if ck["learner"].get("action_contract") != contract:
        raise ValueError(f"Resume requires the {contract} action contract")
    if ck["learner"].get("physics_mode", "baseline") != args.physics_wm:
        raise ValueError("Resume requires the saved --physics-wm mode. Use --init-from for transfer.")


def validate_warm_start(ck, mode, warmup):
    """A different WM starts cold even when the policy has already converged."""
    saved = ck["learner"]
    old_mode = saved.get("physics_mode", "baseline")
    if old_mode == mode and mode != "baseline" and (
        saved.get("physics_version") != PHYSICS_VERSION or saved.get("physics_dim") != PHYSICS_DIM
    ):
        raise ValueError("Cannot transfer incompatible physics WM context")
    if (old_mode != mode or (mode != "baseline" and saved.get("wheel_wm_version") is None)) and (
        warmup.wm_only_iters < Warmup().wm_only_iters
    ):
        raise ValueError("Changing WM mode with --init-from requires at least 300 WM warm-up iterations")


def digest(continuing=False):
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for file in [Path(__file__), *sorted((root / "qyro_t1").glob("*.py"))]:
        h.update(file.name.encode() + b"\0" + file.read_bytes())
    h.update(Path(waypoint_trial.__file__).read_bytes())
    h.update(Path(cat_diagnostics.__file__).read_bytes())
    if not continuing:
        h.update((root / "tools/strict_course.py").read_bytes())
    return h.hexdigest()


def init_from(agent, legs, ck, *, transfer_c=False, change_clock=False):
    """Reuse a matching actor and FPM. Single-contact WM weights are incompatible."""
    from t1.learner import PROPRIO_DIM, WHEEL_WM_VERSION
    from t1.world_reference import CONTRACT
    if ck["learner"].get("action_contract") != CONTRACT:
        raise ValueError("--init-from needs an existing world IK waypoint checkpoint")
    task = ck["task"]
    approved_change = (transfer_c and change_clock and teacher_clock_matches(task)
                       and teacher_clock_matches(legs.settings))
    if (
        ck["hidden"] != 1024 or ck["wheel_kd"] != legs.kd
        or task.get("gait", "trot") not in ("cat", *TEACHER_CLOCKS)
        or (gait_key(task) != gait_key(legs.settings) and not approved_change)
        or ck["learner"]["policy"]["obs_norm.mean"].numel() != PROPRIO_DIM
        or ck["learner"]["policy"]["extra_norm.mean"].numel() != agent.policy.extra_norm.mean.numel()
    ):
        raise ValueError("--init-from requires a compatible T1 teacher, gait, scan width and wheel damping")
    version = ck["learner"].get("wheel_wm_version")
    if version not in (None, WHEEL_WM_VERSION):
        raise ValueError("Unknown wheel WM version")
    same_wm = version is not None and ck["learner"].get("physics_mode", "baseline") == agent.physics_mode
    keys = ("policy", "wm", "fpm") if same_wm else ("policy", "fpm")
    if transfer_c:
        if version != WHEEL_WM_VERSION or agent.physics_mode != "timed":
            raise ValueError("C migration requires a compatible wheel model and a timed WM destination")
        agent._add_contact_risk()
        keys += ("critic", "contact_risk")
        if getattr(agent.task, "hard_hit_weight", 0.) > 0:
            # Legacy heads only see gaps. Keep the other models on a head change.
            agent._add_hard_risk()
            source_model = ck.get("record", {}).get("hard_hit_model", "gap")
            if "hard_risk" in ck["learner"] and source_model == getattr(agent.task, "hard_hit_model", "gap"):
                keys += ("hard_risk",)
    for key in keys:
        agent.models[key].load_state_dict(ck["learner"][key])
    return "wm" in keys


def train(args, pub, ck, deadline):
    from t1.learner import Learner, WHEEL_WM_VERSION
    from t1.train import save, source_hash, stack, statistics
    from t1.world_reference import CONTRACT

    device = args.device
    check_checkpoint(ck, args.dr_profile)
    if ck and ck.get("waypoint_mode", "straight") != args.waypoint_mode:
        raise ValueError("Resume requires the original waypoint mode")
    if args.backend == "isaaclab":
        gait = args.gait
        if ck and (ck["task"].get("gait") != gait or not teacher_clock_matches(ck["task"]) or ck["wheel_kd"] != 0.5):
            raise ValueError("Resume requires the original teacher gait and wheel damping")
    else:
        from qyro_t1.registry import resolve_gait
        gait = resolve_gait(args.gait, [ck] if ck else [], continuing=args.continue_on_contact, training=True)
    if ck:
        validate_resume(ck, args, CONTRACT)
    if args.continue_on_contact and gait not in ("cat", "cat-smooth") and args.lab_task != waypoint_trial.LAB_TROT_TASK:
        raise ValueError("Continuing training on this branch requires --gait cat or cat-smooth")
    torch.set_num_threads(2)
    torch.manual_seed(7)
    source, runner = source_hash(), digest(args.continue_on_contact)
    extended_course = None
    segment = (ck or {}).get("extension")
    if args.extend_from:
        extended_course, segment = waypoint_trial.transfer(ck)
    base = ck["record"]["run_s"] if ck and not args.extend_from else 0
    iteration = ck["iteration"] if ck else 0
    same_code = ck and ck.get("source") == source and (
        ck.get("runner") == runner or lab_scene_resume(ck, runner) or (
            args.continue_on_contact and (ck.get("runner"), runner) == CONTACT_MIGRATION
        )
    )
    if ck and (
        (not args.extend_from and not same_code and not graph_resume(ck, runner))
        or ck["learner"].get("wheel_wm_version") != WHEEL_WM_VERSION
        or ck.get("continue_on_contact", False) != args.continue_on_contact
        or (args.continue_on_contact and ck.get("block_seconds") != args.block_seconds)
        or ck.get("toy_limit_n") != args.limit_n
        or (not args.extend_from and ck.get("budget_s") != args.budget)
        or ck["record"].get("reward_profile", "legacy") != args.reward_profile
    ):
        raise ValueError("Resume requires matching source, curriculum, budget, limit and reward settings")
    warmup = Warmup.resolve(args, ck)
    phases = TrainingPhases(warmup)
    warmup_s = ck["record"]["warmup_s"] if ck and not args.extend_from else 0.
    curriculum = success = None
    initial = None
    if args.continue_on_contact:
        curriculum = ContactCurriculum.restore(
            ck["contact_curriculum"] if ck else None, args.contact_course,
        )
        if extended_course is not None:
            curriculum = extended_course
        if args.lab_task in waypoint_trial.PRECISION_TASKS and args.lab_rebuild_check:
            # Stress C's dense layout before committing to a long GPU run.
            # This flag is restricted to a disposable 20-iteration smoke test.
            curriculum.level = curriculum.levels.index(64)
        if args.init_from:
            initial = load(args.init_from)
            check_checkpoint(initial, args.dr_profile)
            validate_warm_start(initial, args.physics_wm, warmup)
            if (args.backend == "isaaclab" and args.contact_cone != initial["record"].get("contact_cone", "pyramidal")
                    and warmup.wm_only_iters < Warmup().wm_only_iters):
                raise ValueError("Changing the contact cone requires at least 300 WM warm-up iterations")
            if args.lab_task in waypoint_trial.PRECISION_TASKS:
                curriculum = waypoint_trial.lab_c_course(initial)
    else:
        success = StrictCourse.restore(ck, args.success_episodes, args.num_envs)
    init_iteration = initial["iteration"] if initial else (ck or {}).get("init_iteration")
    transfer_c = args.lab_task in waypoint_trial.PRECISION_TASKS and init_iteration is not None
    init_wm_transferred = (ck or {}).get("init_wm_transferred", False)
    begin = time.monotonic()
    publish_at = begin
    env = agent = current = last_completed = None
    lab = args.backend == "isaaclab"
    precision_checks = args.lab_task in waypoint_trial.PRECISION_TASKS
    if precision_checks:
        if initial and not teacher_clock_matches(initial["task"]):
            raise ValueError("Unsupported C teacher clock for transfer")
        origin = ck["record"] if ck else {}
        if initial and initial["task"]["gait"] != gait:
            raise ValueError("Transfer only within one gait. Start the other gait as a fresh teacher.")
        floor = min(TEACHER_CLOCKS[gait])
        start_speed = origin.get("speed_start_mps", initial["task"]["speed"] if initial else floor)
        start_layout = origin.get("speed_start_layout", curriculum.layout)
        if initial and args.teacher_speed_cap < start_speed and not args.explicit_speed:
            args.teacher_speed_cap = start_speed
        def layout_speed():
            return waypoint_trial.speed_for_layout(start_speed, args.teacher_speed_cap,
                                                   args.speed_ramp_windows, curriculum.layout - start_layout,
                                                   gait=gait)
        if ck and ck["task"]["speed"] != ck["record"].get("teacher_speed", floor):
            raise ValueError("Inconsistent saved C teacher speed")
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
        # The optional fresh smoke run rebuilds the same layout *after* a
        # captured Actor has run. A normal warm-up handover can't test this.
        rebuild_check = args.lab_rebuild_check and next_it == 7
        reset = scene != current or rebuild_check
        scene_stats = {}
        if reset:
            if env is not None:
                if lab:
                    from qyro_t1.lab_env import release_scene
                    legs = None
                    scene_stats = release_scene(env, agent, phases)
                    env = None
                    print(f"Lab scene transition #{next_it} seed={seed} toys={toys} {scene_stats}", flush=True)
                else:
                    agent.actor_graph.reset()
                    env.close()
                    env = legs = None
                    gc.collect()
            if args.backend == "isaaclab":
                from qyro_t1.lab_env import LabEnv
                if precision_checks:
                    args.teacher_speed = layout_speed()
                env = LabEnv(args, seed, toys, warming)
            else:
                from mjlab.envs import ManagerBasedRlEnv
                from qyro_t1.registry import env_cfg
                cfg = env_cfg(
                    collect_only=True,
                    limit_n=args.limit_n, seed=seed, toys=toys, dr_profile=args.dr_profile, waypoint_mode=args.waypoint_mode,
                    gait=gait, continue_on_contact=args.continue_on_contact,
                )
                if curriculum:
                    cfg.actions["legs"].mixed_start = warming
                cfg.scene.num_envs = args.num_envs
                cfg.seed = seed
                env = ManagerBasedRlEnv(cfg, device=device)
            legs = env.action_manager.get_term("legs")
            legs.task.physics_wm = args.physics_wm != "baseline"
            legs.task.reward_profile = args.reward_profile
            legs.task.event_weight = args.event_weight
            legs.task.deadline_weight = args.deadline_weight
            legs.task.precision_weight = args.precision_weight
            legs.task.hard_hit_weight = args.hard_hit_weight
            legs.task.hard_hit_model = args.hard_hit_model
            legs.task.risk_feedback = args.risk_feedback == "on"
            if agent is None:
                agent = Learner(legs.task, device, physics_mode=args.physics_wm)
                if lab:
                    agent.actor_graph.enabled = agent.actor_graph.required = args.lab_graph
                    agent.actor_graph.status = "idle" if args.lab_graph else "off"
                    if args.lab_graph:
                        agent.imagination_microbatch = lab_microbatch(agent.policy_batch)
                if initial:
                    init_wm_transferred = init_from(agent, legs, initial, transfer_c=transfer_c,
                                                    change_clock=precision_checks and (args.explicit_speed or gait == "trot-precision"))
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
        sample_time = reset or next_it in (warmup.wm_only_iters + 1, warmup.fpm_bootstrap + 1) or next_it % 25 == 0
        # Include capture and first stable replay in the short Lab acceptance run.
        if args.lab_graph and agent.actor_graph.warmed == 3 and agent.actor_graph.graph is None:
            sample_time = True
        if args.lab_graph and next_it in (warmup.wm_only_iters + 5, warmup.fpm_bootstrap + 5):
            sample_time = True
        agent.timing = StepTimer(device) if sample_time else None
        prefill = phases.begin(agent, next_it, reset=reset)
        policy_elapsed = 0. if warming else max(0., elapsed - warmup_s)
        policy_budget = max(1., args.budget - warmup_s)
        schedule = TrainingSchedule() if transfer_c else TrainingSchedule.for_update(max(1, policy_it))
        legs.task.schedule = schedule
        if curriculum:
            if transfer_c:
                legs.task.contact_cost_scale = 1.0
                actor_lr = 1e-5
            elif segment:
                legs.task.contact_cost_scale = 1.0
                actor_lr = segment["actor_lr"]
            else:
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
        if lab:
            env.begin_rollout(next_it)
        try:
            rows, infos = [], []
            for _ in range(args.rollout + prefill):
                state = legs.policy_state()
                action = agent.act(state, legs.prev, legs.phase, legs.held,
                                   route=legs.route, remaining=legs.remaining, noise_std=.10 if warming else .05)
                env.step(action)
                rows.append(legs.transition)
                infos.append(legs.info)
            del state, action
            physics_replays = getattr(env.sim, "replays", 0) - physics_before
            if args.lab_graph:
                eager_ticks = env.sim.graph_warmup_ticks if reset else 0
                expected = max(0, len(rows) * env.cfg.decimation - eager_ticks)
                if physics_replays != expected:
                    raise RuntimeError(f"Expected {expected} physics graph replays, got {physics_replays}")
            n_rows = len(rows)
            batch = stack(rows)
            del rows
            info = stack(infos)
            del infos
        except Exception:
            # A rollout never updates parameters. Only here (before the
            # optimizer) is the previous shallow state_dict safe to save.
            if lab and last_completed is not None:
                save(args.out, last_completed)
                pub.publish(last_completed["record"])
            raise
        last_completed = None
        if agent.timing:
            agent.timing.mark("collect")
        metrics = statistics(legs.task, batch, info)
        if lab:
            metrics.update(env.fault_stats(), lab_contact_reduction="warp", lab_scene_reset=reset,
                           lab_rebuild_check=rebuild_check, lab_c_transfer=transfer_c, **scene_stats)
        if precision_checks:
            metrics["deadline_weight"] = args.deadline_weight
            metrics["hard_hit_weight"] = args.hard_hit_weight
            metrics["hard_hit_model"] = args.hard_hit_model
            metrics.update(precision_weight=args.precision_weight, toy_shapes=legs.task.toy_shapes,
                           teacher_v2=legs.task.teacher_v2, scene_shapes=scene_shapes(legs.task.toy_shapes, seed),
                           teacher_speed=legs.task.gait.speed, adaptive_speed=legs.task.adaptive_speed,
                           teacher_speed_cap=args.teacher_speed_cap, speed_ramp_windows=args.speed_ramp_windows,
                           speed_start_layout=start_layout, speed_start_mps=start_speed,
                           gait_hz=legs.task.gait.hz, stance_duty=legs.task.gait.duty,
                           finish_lead_m=legs.task.finish_lead_m, fan_fov_deg=legs.task.fan_fov_deg)
        if curriculum:
            summary = {}
            if not warming:
                summary, episodes = record_episodes(
                    args.out, batch, info, iteration=next_it, seed=seed, toys=toys,
                    stage=name, limit_n=args.limit_n, gait=gait,
                )
                curriculum.observe(episodes)
                if precision_checks:
                    metrics.update(cat_diagnostics.arrival_counts(episodes))
            metrics.update(
                **summary, continue_on_contact=True,
                exploration_rho=0.,
                event_weight=args.event_weight, risk_feedback=args.risk_feedback,
                effective_event_weight=legs.task.contact_cost_scale * args.event_weight,
                exploration_std=.10 if warming else .05,
                contact_cost_scale=legs.task.contact_cost_scale, init_iteration=init_iteration,
                init_wm_transferred=init_wm_transferred,
            )
        elif not warming:
            metrics.update(success.observe(batch, info, allow_demote=schedule.allow_demote))
        toy_terminations = info["toy_termination"].sum()
        max_toy_force = info["peak_toy_force_n"].max()
        del info
        # Outside capture and before fitting this rollout. Do not sample
        # a quarantined scene or a cold, unnormalised model.
        if precision_checks and next_it > 1 and not env.rejected and (policy_it == 1 or next_it % 25 == 0):
            metrics.update(cat_diagnostics.dr_probe(agent, batch, next_it))
        if agent.timing:
            agent.timing.mark("metrics")
        losses = phases.update(agent, batch, rejected=env.rejected if lab else ())
        if precision_checks and not warming:
            metrics.update(cat_diagnostics.risk_readout(losses))
        if args.lab_graph and not warming:
            actor_replays = agent.actor_graph.replays - actor_before
            expected = 0 if agent.actor_graph.status == "warming" else agent.policy_batch // agent.imagination_microbatch
            if actor_replays != expected:
                raise RuntimeError(f"Expected {expected} Actor graph replays, got {actor_replays}")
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
            if precision_checks and layout_speed() != args.teacher_speed:
                # A promotion vote at one clock cannot count at a faster clock.
                curriculum.streak = curriculum.impact_streak = 0
                metrics.update(block_streak=0, block_impact_streak=0, next_teacher_speed=layout_speed())
        del batch
        record = dict(
            iteration=iteration,
            steps=args.num_envs * n_rows,
            stage=name,
            toys=toys,
            seed=seed,
            actor_lr=actor_lr,
            source=source,
            runner=runner,
            backend=args.backend, lab_task=args.lab_task, lab_graph_requested=args.lab_graph,
            contact_cone=env.contact_cone if lab else "pyramidal",
            physics_wm=args.physics_wm, physics_dim=agent.physics_dim, wm_input_dim=agent.wm.net[0].in_features,
            physics_version=PHYSICS_VERSION if agent.physics_dim else 0,
            physics_graph_replays=getattr(env.sim, "replays", 0),
            physics_replays_this_iter=physics_replays,
            actor_replays_this_iter=agent.actor_graph.replays - actor_before,
            elapsed_s=round(now - start, 3),
            steps_per_s=round(args.num_envs * n_rows / max(now - start, 1e-6), 1),
            num_envs=args.num_envs, rollout=args.rollout, wm_batch=agent.wm_batch,
            configured_imagination_batch=agent.policy_batch,
            configured_microbatch=agent.imagination_microbatch,
            net_precision=agent.net_precision, actor_graph=agent.actor_graph.status,
            graph_captures=agent.actor_graph.captures, graph_replays=agent.actor_graph.replays,
            compile_requested=torch.device(device).type == "cuda" and os.getenv("TOY_COMPILE") == "1",
            fused_wm=torch.device(device).type == "cuda" and os.environ.get("TOY_FUSED_WM", "1") != "0",
            run_s=round(run_s, 3), warmup_s=round(warmup_s, 3), policy_s=round(run_s - warmup_s, 3),
            action_contract=CONTRACT,
            dr_profile=args.dr_profile, waypoint_mode=args.waypoint_mode,
            gait=gait,
            reward_profile=legs.task.reward_profile,
            toy_limit_n=args.limit_n,
            toy_terminations=int(toy_terminations),
            max_toy_force_n=float(max_toy_force),
            **metrics,
            **losses,
        )
        if segment:
            record.update(extend_iteration=segment["iteration"], lifetime_s=segment["prior_s"] + record["run_s"])
        line = json.dumps(record, allow_nan=False)
        with (args.out / "metrics.jsonl").open("a") as f:
            f.write(line + "\n")
        final = now + max(1.0, now - start) >= deadline or record["run_s"] >= args.budget
        if args.max_iters and iteration - (ck["iteration"] if ck else 0) >= args.max_iters:
            final = True
        boundary = iteration in (warmup.wm_only_iters, warmup.wm_only_iters + 1,
                                 warmup.fpm_bootstrap, warmup.fpm_bootstrap + 1)
        snapshot = iteration == args.snapshot_at
        # Save the next layout and the last complete update before teardown,
        # even if allocating the next environment fails before collection.
        layout_change = lab and metrics.get("block_decision") in ("hold", "promote", "demote")
        publish = final or boundary or snapshot or layout_change or now >= publish_at
        if lab or publish:
            last_completed = dict(
                **pack_checkpoint(args.dr_profile),
                backend=args.backend, lab_task=args.lab_task,
                waypoint_mode=args.waypoint_mode,
                format="qyro_t1_tgi_v1",
                task=legs.settings,
                hidden=1024,
                toy_limit_n=args.limit_n,
                learner=agent.state_dict(),
                iteration=iteration,
                wheel_kd=legs.kd,
                rng=torch.get_rng_state(),
                budget_s=args.budget, warmup=asdict(warmup), extension=segment,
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
            )
        if publish:
            save(args.out, last_completed)
            last_completed = None
            if snapshot:
                target = args.out / f"iteration-{iteration}.pt"
                tmp = target.with_suffix(".tmp")
                shutil.copyfile(args.out / "latest.pt", tmp)
                tmp.replace(target)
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
    parser.add_argument("--backend", choices=("mjlab", "isaaclab"))
    parser.add_argument("--lab-task", choices=(LAB_TASK, *waypoint_trial.PRECISION_TASKS),
                        help="Lab Waypoint Cat or precision Trot + ContactRisk. C fixes deploy, timed WM, Risk on and event weight 3.75")
    parser.add_argument("--lab-graph", action=argparse.BooleanOptionalAction,
                        help="Require physics and Actor CUDA graphs (default on Lab CUDA)")
    parser.add_argument("--physics-wm", choices=MODES,
                        help="WM ablation (default timed on Lab, baseline on mjlab)")
    parser.add_argument("--max-iters", type=int, help="Cap additional rollout updates for a smoke test")
    parser.add_argument("--contact-cone", choices=("pyramidal", "elliptic"),
                        help="Lab friction cone. Default keeps the original solver or the resumed checkpoint.")
    parser.add_argument("--lab-rebuild-check", action="store_true",
                        help="Fresh Lab smoke test only: rebuild before iteration 7 (C tests 64 toys)")
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--budget", type=float, default=86400)
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path)
    source.add_argument("--init-from", type=Path,
                        help="Transfer Cat actor and FPM. C also transfers Critic, Risk, difficulty and compatible WM")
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
    parser.add_argument("--gait", choices=GAITS, help="Fresh cat training defaults to cat-smooth (9x9). Evaluation and resume infer the checkpoint gait.")
    parser.add_argument("--reward-profile", choices=("legacy", DEFAULT_REWARD), default=DEFAULT_REWARD)
    Warmup.add_options(parser)
    add_option(parser)
    waypoints.add_option(parser)
    waypoint_trial.teacher_options(parser)
    parser.set_defaults(dr_profile=None, waypoint_mode=None)
    source.add_argument("--extend-from", type=Path, help="Add a new training budget to the original 32-toy 07dbf27 run")
    parser.add_argument("--risk-feedback", choices=("on", "shadow"), help="Include the learned risk penalty in imagination or fit only")
    parser.add_argument("--event-weight", type=float, help="Penalty for a new toy-contact event before the common ramp")
    parser.add_argument("--deadline-weight", type=float,
                        help="Lab C-DR only. Weight of the signed reduction in finish-line deficit (default 0)")
    parser.add_argument("--hard-hit-weight", type=float,
                        help="Lab C-DR only. Penalty weight for toy impacts above 60 N per control step (default 0)")
    parser.add_argument("--hard-hit-model", choices=waypoint_trial.HARD_HIT_MODELS,
                        help="Hard-hit features (default gap). Closing speed requires C-DR and positive --hard-hit-weight")
    parser.add_argument("--snapshot-at", type=int, help="Keep a standalone checkpoint at this absolute update")
    args = parser.parse_args()
    try:
        prepare_backend(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.max_iters is not None and args.max_iters < 1:
        parser.error("--max-iters must be positive")
    if args.lab_rebuild_check and (
        args.backend != "isaaclab" or args.resume or args.init_from
        or (args.wm_only_iters, args.fpm_bootstrap, args.max_iters) != (1, 6, 20)
    ):
        parser.error("--lab-rebuild-check requires a fresh Lab run with --wm-only-iters 1 --fpm-bootstrap 6 --max-iters 20")
    if args.snapshot_at is not None and args.snapshot_at < 1:
        parser.error("--snapshot-at must be positive")
    if (args.risk_feedback is not None or args.event_weight is not None) and not args.continue_on_contact:
        parser.error("Risk feedback and event weight require --continue-on-contact")
    cuda = torch.device(args.device).type == "cuda"
    if args.num_envs is None:
        args.num_envs = int(os.getenv("NUM_ENVS", "2048" if cuda else "64"))
    if args.success_episodes is not None and args.success_episodes < 1:
        parser.error("--success-episodes must be positive")
    if args.continue_on_contact and args.success_episodes is not None:
        parser.error("--success-episodes applies only to strict training")
    if args.contact_course and not args.continue_on_contact:
        parser.error("--contact-course requires --continue-on-contact")
    if args.init_from and not args.continue_on_contact:
        parser.error("--init-from requires --continue-on-contact")
    if args.gait == "trot-precision" and args.lab_task != waypoint_trial.LAB_TROT_TASK:
        parser.error("trot-precision requires --lab-task trot-waypoint-c-dr")
    if args.continue_on_contact:
        if args.gait == "trot" or args.reward_profile != DEFAULT_REWARD:
            parser.error("--continue-on-contact requires a Cat or precision Trot teacher with --reward-profile stable-progress")
    if (
        not 0 < args.seconds <= args.budget <= 86400
        or min(args.num_envs, args.rollout, args.block_seconds, args.sync_seconds) < 1
    ):
        parser.error("Use positive counts and 0 < seconds <= budget <= 86400")
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / name).exists() for name in ("progress.json", "metrics.jsonl", "episodes.jsonl", "latest.pt", "dr_resolved.json")):
        raise FileExistsError("Use a fresh output directory")
    path = args.resume or args.extend_from
    ck = load(path) if path else None
    if args.backend == "isaaclab" and args.contact_cone is None:
        args.contact_cone = (ck or {}).get("record", {}).get("contact_cone", "pyramidal")
    try:
        waypoint_trial.configure(args, ck)
        args.explicit_speed = args.teacher_speed is not None
        waypoint_trial.configure_teacher(args, ck)
    except ValueError as exc:
        parser.error(str(exc))
    pub = Publisher(args.out, ck["iteration"] if ck else 0)
    try:
        with timed_defaults(cuda):
            deadline = time.monotonic() + args.seconds
            if cuda and args.backend == "isaaclab":
                # Physics capture and all Torch work share a non-default stream.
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
