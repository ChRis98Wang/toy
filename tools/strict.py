"""Train or evaluate TGI with strict toy contact limits or continuous contact scoring."""

import argparse
import math
from collections import Counter, defaultdict
from copy import copy
from dataclasses import asdict
import json
from pathlib import Path
from statistics import fmean

import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

from qyro_t1 import STRICT_ID
from qyro_t1.contacts import DEFAULT_LIMIT_N
from qyro_t1.guidance import Guidance
from qyro_t1.registry import env_cfg, resolve_gait
from t1 import robot
from t1 import waypoints
from t1.domain import add_option, check_checkpoint, manifest
from t1.gait import GAITS
from t1.foot_scan import scan_metrics
from t1.gait_cost import local_feet, spans
from t1.learner import Learner
from t1.warmup import Warmup
from t1.sim import DT
from t1.task import DEFAULT_REWARD, REWARD_PROFILES
from t1.train import GEOMETRY, gait_statistics, load, support_rates
from tools.eval_trace import EvalPhysics
from tools.probes import BODIES


GUIDANCE_MODES = ("clearance", "placement", "both")


def _trace_name(toys, seed_index, seed, lane):
    return f"toy-{toys:03d}-{seed_index:03d}-seed-{seed}-lane-{lane:03d}.npz"


def train(args):
    if args.reward_profile == "launch-stability" and not args.start_line_only:
        raise ValueError("launch-stability requires --start-line-only; use it for both A and B")
    if any((args.out / n).exists() for n in ("latest.pt", "metrics.jsonl", "episodes.jsonl", "dr_resolved.json")):
        raise FileExistsError("Select a new --out directory to preserve previous weights")
    continuing = getattr(args, "continue_on_contact", False)
    if continuing and args.reward_profile != DEFAULT_REWARD:
        raise ValueError("--continue-on-contact training requires --reward-profile stable-progress")
    ck = load(args.resume) if args.resume else None
    if ck:
        check_checkpoint(ck, args.dr_profile)
        if ck.get("waypoint_mode", "straight") != getattr(args, "waypoint_mode", "straight"):
            raise ValueError("Resume requires the original waypoint mode")
        if ck.get("continue_on_contact", False) != continuing:
            raise ValueError("Resume requires the same --continue-on-contact setting")
        if continuing and ck.get("toy_limit_n") != args.limit_n:
            raise ValueError("Resume requires the same --limit-n for contact scoring")
        if ck.get("record", {}).get("reward_profile", "legacy") != args.reward_profile:
            raise ValueError("Resume requires the same --reward-profile as the training run")
    gait = resolve_gait(args.gait, [ck] if ck else [], continuing=continuing, training=True)
    if continuing and gait not in ("cat", "cat-smooth"):
        raise ValueError("--continue-on-contact training requires --gait cat or cat-smooth")
    cfg = env_cfg(
        limit_n=args.limit_n, seed=args.seed, toys=args.toys, dr_profile=args.dr_profile, waypoint_mode=getattr(args, "waypoint_mode", "straight"),
        gait=gait, continue_on_contact=continuing,
    )
    cfg.scene.num_envs = args.num_envs
    cfg.actions["legs"].mixed_start = not args.start_line_only
    opts = asdict(load_rl_cfg(STRICT_ID))
    opts["num_steps_per_env"] = args.rollout
    opts["warmup"] = asdict(Warmup.resolve(args, ck if args.resume else None))
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=args.device), clip_actions=None)
    try:
        env.unwrapped.action_manager.get_term("legs").task.reward_profile = args.reward_profile
        runner = load_runner_cls(STRICT_ID)(env, opts, args.out, args.device)
        if args.resume:
            runner.load(args.resume)
        runner.learn(args.iters)
    finally:
        env.close()


@torch.no_grad()
def evaluate(args, seed, seed_index=0):
    # Pair both start phases at the same starting line for every controller.
    continuing = getattr(args, "continue_on_contact", False)
    checkpoints = [load(path) for path in args.checkpoint]
    gait = resolve_gait(getattr(args, "gait", None), checkpoints, continuing=continuing)
    cfg = env_cfg(
        play=True, limit_n=args.limit_n, seed=seed, toys=args.toys, dr_profile=args.dr_profile, waypoint_mode=getattr(args, "waypoint_mode", "straight"),
        gait=gait, continue_on_contact=continuing,
    )
    modes = GUIDANCE_MODES if args.guidance else ()
    cfg.scene.num_envs = n = 2 * (1 + len(args.checkpoint) + len(modes))
    # mjlab takes ceil(duration / dt). Avoid an extra tick from float rounding.
    cfg.episode_length_s = math.nextafter(args.steps * DT, 0.)
    env = ManagerBasedRlEnv(cfg, device=args.device)
    physics = None
    try:
        legs = env.action_manager.get_term("legs")
        legs.task.reward_profile = getattr(args, "reward_profile", DEFAULT_REWARD)
        agents, labels = [], ["reference"]
        training_profiles = [None]
        for path, ck in zip(args.checkpoint, checkpoints):
            agent = Learner(legs.task, args.device, ck["hidden"])
            agent.load_state_dict(ck["learner"])
            labels.append(f"{path.name}@{ck['iteration']}")
            agents.append(agent)
            training_profiles.append(ck.get("record", {}).get("reward_profile"))
        guided = {mode: Guidance(legs.task, 2) for mode in modes}
        labels.extend(modes)
        controller_modes = ["reference", *(["policy"] * len(agents)), *modes]
        env.reset()
        metadata = {} if args.dr_profile == "off" else {
            "domain": manifest(env, args.dr_profile, seed, args.toys, evaluation=True)
        }
        legs.phase[:] = torch.tensor([0.0, 0.5] * (n // 2), device=args.device)
        legs.sync_target()
        metadata.update(waypoint_mode=legs.cfg.waypoint_mode, field_width_m=2 * legs.task.half_width)
        if legs.route is not None:
            metadata["first_waypoint_xy_yaw"] = legs.route[0, :3].tolist()
            switches = legs.phase.new_zeros(n)
            hits, cross_track = torch.zeros_like(switches), torch.zeros_like(switches)
        trace_dir = getattr(args, "trace_dir", None)
        physics = EvalPhysics(env, legs, args.steps, record=trace_dir is not None)
        for j, agent in enumerate(agents, start=1):
            physics.capture_policy(agent, 2 * j)
        live = torch.ones(n, dtype=torch.bool, device=args.device)
        landings = torch.zeros(n, dtype=torch.long, device=args.device)
        precise = torch.zeros_like(landings)
        precise_cm = torch.zeros_like(landings)
        overlaps = torch.zeros_like(landings)
        toy_landings = torch.zeros_like(landings)
        geometry = legs.prev.new_empty(args.steps, n, 3)
        scheduled = torch.empty(args.steps, n, 4, device=args.device, dtype=torch.bool)
        loaded = torch.empty_like(scheduled)
        for step in range(1, args.steps + 1):
            action = torch.zeros_like(legs.prev)
            state = legs.state()
            observed = legs.policy_state()
            for j, agent in enumerate(agents, start=1):
                sl = slice(2 * j, 2 * j + 2)
                action[sl] = agent.act(
                    tuple(x[sl] for x in observed), legs.prev[sl], legs.phase[sl], legs.held[sl],
                    route=None if legs.route is None else legs.route[sl], remaining=legs.remaining[sl],
                )
            for j, (mode, controller) in enumerate(guided.items(), start=1 + len(agents)):
                sl = slice(2 * j, 2 * j + 2)
                action[sl] = controller.act(
                    tuple(x[sl] for x in state),
                    legs.phase[sl],
                    placement=mode != "clearance",
                    clearance=mode != "placement",
                )
                legs.external_block[sl] = controller.blocked.any(-1)
                if trace_dir is not None and mode in ("placement", "both"):
                    physics.capture_placement(2 * j, controller)
            physics.begin_step(live, action)
            # Contact-force kernels run outside sim.step's own device scope.
            with wp.ScopedDevice(env.sim.wp_device):
                _, _, terminated, timeout, _ = env.step(action)
            b, info = legs.transition, legs.info
            physics.finish_step(b, info)
            if "route" in b:
                changed = live & (b["route"][:, 5] != b["next_route"][:, 5])
                switches += changed
                hits += changed & (info["route_distance_m"] < waypoints.REACHED)
                cross_track += info["route_cross_track_m"] * live
            # mjlab rounds durations up. E.g. (14 * 0.02) / 0.02 can exceed 14,
            # so close every remaining lane at the requested integer step count.
            stop = live.clone() if step == args.steps else live & (terminated | timeout)
            feet = legs.task.feet(b["next_s"])
            geometry[step - 1] = spans(local_feet(feet[..., :2], *b["next_s"][:2]))
            stance = legs.task.gait.clock(legs.task.advance(b["phase"]))[0]
            scheduled[step - 1] = stance
            loaded[step - 1] = b["next_contact"] >= .5
            x = feet[..., 0]
            td = live[:, None] & info["touchdown"] & (x >= 0.30) & (x <= 2.90)
            landings += td.sum(-1)
            safe = td & info["target_valid"] & ~info["unsafe"] & ~info["foot_toy"]
            precise += (safe & (info["error"] <= 0.05)).sum(-1)
            if legs.task.smooth:
                precise_cm += (safe & (info["error"] <= 0.01)).sum(-1)
                overlaps += (info["landing_overlap"] & td).sum(-1)
                toy_landings += (info["foot_toy"] & td).sum(-1)
            for i in stop.nonzero(as_tuple=True)[0].tolist():
                # The last control interval need not contain the first impact.
                event = physics.events.get(i, {})
                body = event.get("body", -1)
                reason = next(
                    (k for k in ("toy_termination", "target_blocked", "fall", "outside", "goal") if bool(info[k][i])),
                    "timeout",
                )
                contact_leg = robot.LEGS[body % 4] if 0 <= body < 12 else "base" if body == 12 else None
                controller = i // 2
                mode = controller_modes[controller]
                steering = {}
                if "route" in b:
                    steering = dict(
                        waypoint_switches=int(switches[i]), waypoint_hit_count=int(hits[i]),
                        mean_cross_track_cm=float(cross_track[i]) * 100 / step,
                    )
                row = dict(
                    **metadata, **steering,
                    # Include this lane's terminal interval, never its auto-reset trajectory.
                    **gait_statistics(geometry[:step, i], scheduled[:step, i], loaded[:step, i]),
                    seed=seed,
                    toys=args.toys,
                    limit_n=args.limit_n,
                    controller=labels[controller],
                    controller_index=controller,
                    controller_mode=mode,
                    **(scan_metrics(agents[controller - 1]) if mode == "policy" else {}),
                    training_reward_profile=training_profiles[controller] if mode == "policy" else None,
                    reward_profile=legs.task.reward_profile,
                    gait=gait,
                    gait_hz=legs.task.gait.hz,
                    stance_duty=legs.task.gait.duty,
                    explicit_targets=mode in ("placement", "both"),
                    checkpoint_index=controller - 1 if mode == "policy" else None,
                    phase=0.5 * (i % 2),
                    steps=step,
                    max_steps=args.steps,
                    reason=reason,
                    outcome={"toy_termination": "collision", "goal": "clean_goal"}.get(reason, reason),
                    x_m=float(b["next_s"][0][i, 0]),
                    field_landings=int(landings[i]),
                    precise=int(precise[i]),
                    first_body=BODIES[body] if body >= 0 else None,
                    contact_leg=contact_leg,
                    clock_stance=event.get("clock_stance"),
                    first_substep=event.get("first_substep"),
                    first_time_s=event.get("first_time_s"),
                    first_distance_m=event.get("first_distance_m"),
                    first_toy=event.get("first_toy"),
                    first_force_n=event.get("first_force_n", 0.0),
                    peak_force_n=float(info["peak_toy_force_n"][i]),
                )
                if legs.task.smooth:
                    row.update(precise_1cm=int(precise_cm[i]), landing_overlaps=int(overlaps[i]),
                               toy_landings=int(toy_landings[i]))
                if continuing:
                    count = int(info["episode_toy_events"][i])
                    row.update(
                        continue_on_contact=True,
                        toy_events=count,
                        unique_toys=int(info["episode_unique_toys"][i]),
                        toy_ids=[
                            f"toy_{index:03d}" for index in info["episode_toy_mask"][i].nonzero(as_tuple=True)[0].tolist()
                        ],
                        toy_contact_s=float(info["episode_toy_contact_s"][i]),
                        peak_force_n=float(info["episode_peak_toy_force_n"][i]),
                        mean_event_peak_n=float(info["episode_mean_event_peak_n"][i]) if count else None,
                        toy_impulse_ns=float(info["episode_toy_impulse_ns"][i]),
                        dx_m=float(info["episode_dx_m"][i]),
                        goal=reason == "goal",
                        clean_goal=reason == "goal" and count == 0,
                        contact_goal=reason == "goal" and count > 0,
                    )
                    if row["contact_goal"]:
                        row["outcome"] = "contact_goal"
                if trace_dir is not None:
                    trace_file = _trace_name(args.toys, seed_index, seed, i)
                    row["pre_event"] = physics.write(
                        trace_dir / trace_file, i, step, row["first_time_s"], contact_leg
                    )
                    row["trace_file"] = trace_file
                yield row
            live &= ~stop
            if not live.any():
                break
    finally:
        if physics is not None:
            physics.close()
        env.close()


def _contact_summary(group):
    """Aggregate all episodes, weighting mean event peaks by event count."""
    count = sum(r["toy_events"] for r in group)
    goals = sum(r["reason"] == "goal" for r in group)
    net_m = sum(r["dx_m"] for r in group)
    touched_goals = sum(r["contact_goal"] for r in group)
    return dict(
        continue_on_contact=True,
        goals=goals,
        goal_rate=goals / len(group),
        contact_goals=touched_goals,
        contact_goal_rate=touched_goals / len(group),
        episodes_with_contact=sum(r["toy_events"] > 0 for r in group),
        toy_events=count,
        mean_toy_events=count / len(group),
        mean_unique_toys=fmean(r["unique_toys"] for r in group),
        mean_toy_contact_s=fmean(r["toy_contact_s"] for r in group),
        mean_peak_force_n=fmean(r["peak_force_n"] for r in group),
        max_peak_force_n=max(r["peak_force_n"] for r in group),
        mean_event_peak_n=(
            sum(r["mean_event_peak_n"] * r["toy_events"] for r in group if r["toy_events"]) / count
            if count else None
        ),
        mean_toy_impulse_ns=fmean(r["toy_impulse_ns"] for r in group),
        mean_dx_m=net_m / len(group),
        events_per_net_m=count / net_m if net_m > 0 else None,
    )


def _gait_summary(group):
    """Weight support by valid samples and mean widths by actual control steps."""
    if "clock_match_steps" not in group[0]:
        # Old episode records did not track leg-specific denominators.
        support = [sum(col) for col in zip(*(r.get("support_steps", []) for r in group))]
        swings = sum(r.get("swing_samples", 0) for r in group)
        return dict(
            support_steps=support,
            three_plus_rate=sum(support[3:]) / sum(support) if sum(support) else None,
            swing_unloaded_rate=sum(r["swing_unloaded"] for r in group) / swings if swings else None,
        )
    totals = {}
    for key in ("support_steps", "stance_samples_per_foot", "stance_loaded_steps_per_foot",
                "swing_unloaded_steps_per_foot"):
        totals[key] = [sum(col) for col in zip(*(r[key] for r in group))]
    for key in ("clock_match_steps", "diagonal_steps", "diagonal_match_steps",
                "handoff_steps", "handoff_under_three_steps"):
        totals[key] = sum(r[key] for r in group)
    totals.update(support_rates(totals))
    # Do not average episode percentiles. P95 is available on each episode.
    steps = sum(totals["support_steps"])
    for name in GEOMETRY:
        key = name + "_cm"
        totals[key] = sum(r[key] * r["steps"] for r in group) / steps
    return totals


def _summary_groups(rows):
    # Names alone can coincide, e.g. two different runs' latest.pt at the same iteration.
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["toys"], row["controller_index"]].append(row)
    for (toys, index), episodes in sorted(grouped.items()):
        first = episodes[0]
        for phase in ("all", 0.0, 0.5):
            group = episodes if phase == "all" else [r for r in episodes if r["phase"] == phase]
            if not group:
                continue
            reasons = Counter(r["reason"] for r in group)
            contacts = _contact_summary(group) if first.get("continue_on_contact") else {}
            clean_goals = reasons["goal"] - contacts.get("contact_goals", 0)
            distances = [r["first_distance_m"] for r in group if r["first_distance_m"] is not None]
            landings = sum(r["field_landings"] for r in group)
            precise = sum(r["precise"] for r in group)
            extra = {}
            if "precise_1cm" in first:
                extra.update(
                    precision_1cm_rate=sum(r["precise_1cm"] for r in group) / landings if landings else None,
                    landing_overlap_rate=sum(r["landing_overlaps"] for r in group) / landings if landings else None,
                    field_toy_rate=sum(r["toy_landings"] for r in group) / landings if landings else None,
                )
            yield dict(
                **extra,
                **_gait_summary(group),
                toys=toys,
                controller_index=index,
                controller=first["controller"],
                controller_mode=first["controller_mode"],
                training_reward_profile=first.get("training_reward_profile"),
                checkpoint_index=first["checkpoint_index"],
                phase=phase,
                episodes=len(group),
                clean_goals=clean_goals,
                clean_goal_rate=clean_goals / len(group),
                **contacts,
                mean_x_m=fmean(r["x_m"] for r in group),
                first_distance_count=len(distances),
                mean_first_distance_m=fmean(distances) if distances else None,
                reason_counts=reasons,
                first_body_counts=Counter(r["first_body"] for r in group if r["first_body"] is not None),
                field_landings=landings,
                precise=precise,
                precision_rate=precise / landings if landings else None,
            )


def _prepare_outputs(args, parser):
    """Preflight the whole sweep before starting physics or writing a partial set."""
    files = []
    summary = None
    if args.output:
        summary = args.output.with_name(args.output.stem + "-summary.json")
        files.extend((args.output, summary))
        if args.trace_dir is None and not args.no_trace:
            args.trace_dir = args.output.with_name(args.output.stem + "-traces")
    if args.trace_dir:
        modes = len(GUIDANCE_MODES) if args.guidance else 0
        lanes = 2 * (1 + len(args.checkpoint) + modes)
        files.extend(
            args.trace_dir / _trace_name(toys, i, seed, lane)
            for toys in args.toys
            for i, seed in enumerate(args.seeds)
            for lane in range(lanes)
        )
    targets = {path.resolve() for path in files}
    if len(targets) != len(files) or any(targets.intersection(path.parents) for path in targets):
        parser.error("Conflicting paths for --output, summary or --trace-dir")
    for path in files:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Evaluation output already exists: {path}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.trace_dir:
        args.trace_dir.mkdir(parents=True, exist_ok=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    training = modes.add_parser("train")
    Warmup.add_options(training)
    testing = modes.add_parser("eval")
    for mode in (training, testing):
        mode.add_argument("--gait", choices=GAITS, help="Fresh cat training defaults to cat-smooth (9x9). Evaluation and resume infer the checkpoint gait.")
        mode.add_argument("--reward-profile", choices=REWARD_PROFILES, default=DEFAULT_REWARD)
        mode.add_argument("--limit-n", type=float, default=DEFAULT_LIMIT_N)
        mode.add_argument(
            "--continue-on-contact", action="store_true",
            help="Score over-limit toy contacts throughout the episode instead of ending on first contact",
        )
        mode.add_argument("--device", default="cpu" if mode is testing else "cuda:0")
    training.add_argument("--toys", type=int, default=112)
    training.add_argument("--resume", type=Path)
    training.add_argument("--iters", type=int, default=10)
    training.add_argument("--num-envs", type=int, default=64)
    training.add_argument("--rollout", type=int, default=40)
    training.add_argument("--seed", type=int, default=7)
    training.add_argument("--start-line-only", action="store_true")
    training.add_argument("--out", type=Path, required=True)
    testing.add_argument(
        "--toys", type=int, nargs="+", default=[112],
        help="One or more toy counts for the same seeds and controllers (e.g. 16 32 64 96 112)",
    )
    testing.add_argument("--checkpoint", nargs="*", type=Path, default=[])
    testing.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103])
    testing.add_argument("--steps", type=int, default=900)
    testing.add_argument("--output", type=Path, help="Episode JSONL plus a sibling <stem>-summary.json")
    trace = testing.add_mutually_exclusive_group()
    trace.add_argument(
        "--trace-dir", type=Path,
        help="4 ms solver and 20 ms controller traces (default with --output: <stem>-traces/)",
    )
    trace.add_argument("--no-trace", action="store_true", help="Skip NPZ traces and keep the episode and summary results")
    testing.add_argument(
        "--guidance", action="store_true", help="Compare clearance and terrain-guided placement"
    )
    add_option(training)
    add_option(testing, evaluation=True)
    waypoints.add_option(training)
    waypoints.add_option(testing)
    testing.set_defaults(waypoint_mode=None)
    args = parser.parse_args()
    if args.mode == "eval" and args.waypoint_mode is None:
        modes = {load(path).get("waypoint_mode", "straight") for path in args.checkpoint}
        if len(modes) > 1:
            parser.error("For mixed checkpoints select a shared --waypoint-mode fan or straight")
        args.waypoint_mode = next(iter(modes), "straight")
    torch.set_num_threads(2)
    if args.mode == "train":
        if min(args.iters, args.num_envs, args.rollout) < 1:
            parser.error("iterations, environments and rollout length must be positive")
        return train(args)
    if not 1 <= args.steps <= 900:
        parser.error("steps must be between 1 and 900")
    if len(set(args.toys)) != len(args.toys) or any(not 0 <= n <= 128 for n in args.toys):
        parser.error("--toys must contain distinct counts between 0 and 128")
    summary_path = _prepare_outputs(args, parser)
    rows = []
    for toys in args.toys:
        scene = copy(args)
        scene.toys = toys
        for i, seed in enumerate(args.seeds):
            rows.extend(evaluate(scene, seed, i))
    result = "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
    print(result, end="")
    if args.output:
        summary = dict(
            schema_version=2 if args.continue_on_contact else 1,
            continue_on_contact=args.continue_on_contact,
            toys=args.toys,
            seeds=args.seeds,
            max_steps=args.steps,
            limit_n=args.limit_n,
            gait=rows[0]["gait"] if rows else args.gait or "trot",
            reward_profile=args.reward_profile,
            dr_profile=args.dr_profile, waypoint_mode=getattr(args, "waypoint_mode", "straight"),
            groups=list(_summary_groups(rows)),
        )
        report = json.dumps(summary, indent=2, allow_nan=False) + "\n"
        with args.output.open("x") as f:
            f.write(result)
        with summary_path.open("x") as f:
            f.write(report)


if __name__ == "__main__":
    main()
