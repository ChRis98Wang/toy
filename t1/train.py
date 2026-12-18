"""Train ANYmal-style TGI on MuJoCo-Warp transitions from the QYRO T1."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch

from .course import FINISH, START
from .waypoints import REACHED
from .gait_cost import REWARD_VERSION, local_feet, spans
from .learner import Learner
from .sim import Simulator
from .task import Task


def source_hash():
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for f in [root / "assets/t1.xml", *sorted((root / "t1").rglob("*.py"))]:
        h.update(str(f.relative_to(root)).encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def stack(rows):
    return {
        k: (
            tuple(torch.stack(xs) for xs in zip(*values))
            if isinstance(values[0], tuple)
            else torch.stack(values)
        )
        for k in rows[0]
        for values in [[r[k] for r in rows]]
    }


GEOMETRY = ("front_width", "rear_width", "fore_hind_span")


def support_rates(counts):
    """Per-step and per-foot rates, also used after pooling episode counts."""
    support = counts["support_steps"]
    n = sum(support)
    rates = dict(
        three_plus_rate=sum(support[3:]) / n,
        clock_match_rate=counts["clock_match_steps"] / n,
    )
    for metric, window in (("diagonal_match", "diagonal"), ("handoff_under_three", "handoff")):
        samples = counts[window + "_steps"]
        rates[metric + "_rate"] = counts[metric + "_steps"] / samples if samples else None
    stance = counts["stance_samples_per_foot"]
    for metric, samples in (("stance_loaded", stance), ("swing_unloaded", [n - k for k in stance])):
        hits = counts[metric + "_steps_per_foot"]
        rates[metric + "_per_foot"] = [h / k if k else None for h, k in zip(hits, samples)]
        rates[metric + "_rate"] = sum(hits) / sum(samples) if sum(samples) else None
    rates["swing_samples"] = 4 * n - sum(stance)
    rates["swing_unloaded"] = sum(counts["swing_unloaded_steps_per_foot"])
    return rates


def gait_statistics(geometry, stance, loaded):
    """Measure simultaneous feet and actual contact against the hard command clock."""
    stance, loaded = stance.reshape(-1, 4), loaded.reshape(-1, 4)
    matched = (stance == loaded).all(-1)
    # FL/RR or FR/RL alone. A wrong pair cannot pass by matching the foot count.
    fl, fr, rl, rr = stance.unbind(-1)
    diagonal = (fl == rr) & (fr == rl) & (fl != fr)
    handoff = stance.all(-1)
    support = loaded.sum(-1)
    events = torch.stack((
        *(support == k for k in range(5)),
        matched, diagonal, diagonal & matched, handoff, handoff & (support < 3),
    )).sum(1).tolist()
    scheduled, carried, free = torch.stack((stance, stance & loaded, ~stance & ~loaded)).sum(1).tolist()
    result = dict(
        support_steps=events[:5],
        clock_match_steps=events[5],
        diagonal_steps=events[6],
        diagonal_match_steps=events[7],
        handoff_steps=events[8],
        handoff_under_three_steps=events[9],
        stance_samples_per_foot=scheduled,
        stance_loaded_steps_per_foot=carried,
        swing_unloaded_steps_per_foot=free,
    )
    result.update(support_rates(result))
    cm = 100 * geometry.reshape(-1, 3)
    mean, p95 = torch.stack((cm.mean(0), cm.quantile(.95, dim=0))).tolist()
    for key, avg, tail in zip(GEOMETRY, mean, p95):
        result[key + "_cm"] = avg
        result[key + "_p95_cm"] = tail
    return result


@torch.no_grad()
def wheel_statistics(batch):
    """Solver measurements per RL/RR wheel over all environment control steps.

    Sectors are bottom, top, front and back. A hit can last one substep even
    when the 20 ms force average vanishes. Supported means bottom support in
    this step and sustained requires support in the preceding step as well.
    Both joint rates still use all steps as their denominator.
    """
    if not {"wheel_forces", "wheel_toy_forces", "wheel_toy_hit"} <= batch.keys():
        return {}
    hits = batch["wheel_toy_hit"]
    stumble = hits[..., 2:].any(-1)
    supported = stumble & (batch["next_contact"][..., 2:] >= .5)
    sustained = supported & (batch["contact"][..., 2:] >= .5)
    toy = batch["wheel_toy_forces"]
    ground_z = batch["wheel_forces"][..., 0, 2] - toy[..., 0, 2]
    # Keep vertical signs and avoid cancelling front and back impacts.
    side_xy = toy[..., 2:, :2].norm(dim=-1).sum(-1)
    values = dict(
        wheel_stumble_rate=stumble,
        wheel_supported_stumble_rate=supported,
        wheel_sustained_stumble_rate=sustained,
        wheel_ground_bottom_fz_n=ground_z,
        wheel_toy_bottom_fz_n=toy[..., 0, 2],
        wheel_toy_top_fz_n=toy[..., 1, 2],
        wheel_toy_side_fxy_n=side_xy,
    )
    # A single device read for the entire rollout.
    rows = torch.cat((hits, torch.stack(tuple(values.values()), -1)), -1)
    summary = rows.flatten(0, -3).mean(0).T.tolist()
    return dict(zip(values, summary[4:]), wheel_toy_hit_rate_by_sector=[list(col) for col in zip(*summary[:4])])


def statistics(task, batch, info):
    td = info["touchdown"]
    fp = task.feet(batch["next_s"])
    field = (fp[..., 0] >= START) & (fp[..., 0] <= FINISH)
    landed = td & field
    good = landed & info["target_valid"] & ~info["foot_toy"] & ~info["unsafe"] & (info["error"] <= 0.05)

    def rate(x, mask):
        return x[mask].float().mean().item() if mask.any().item() else None

    stance = task.gait.clock(task.advance(batch["phase"]))[0]
    geometry = spans(local_feet(fp[..., :2], *batch["next_s"][:2]))
    gait = gait_statistics(geometry, stance, batch["next_contact"] >= .5)
    if "spread_cost" in info:
        schedule = task.schedule
        gait.update(gait_reward_version=REWARD_VERSION, gait_cost_scale=schedule.gait,
                    target_window_scale=schedule.target, approach_cost_scale=schedule.approach,
                    wheel_cost_scale=schedule.wheel)
    costs = [key for key in ("spread_cost", "coordination_cost", "phase_cost", "approach_cost", "target_window_cost", "wheel_stumble_cost") if key in info]
    if costs:
        gait.update(zip(costs, torch.stack([info[key].mean() for key in costs]).tolist()))
    if "spread_cost" in info:
        # Preserve unweighted component means for comparisons across updates.
        gait["weighted_aux_cost"] = (
            schedule.gait * (gait["spread_cost"] + gait["phase_cost"] + gait["coordination_cost"])
            + schedule.target * gait.get("target_window_cost", 0.)
            + schedule.approach * gait["approach_cost"]
        )
    precision = {}
    if "landing_toy_cost" in info:
        precision = {key: info[key].mean().item() for key in ("landing_toy_cost", "stance_slip_mps", "landing_cost")}
        precision.update(
            field_precise_1cm_rate=rate(good & (info["error"] <= 0.01), landed),
            field_landing_overlap_rate=rate(info["landing_overlap"], landed),
        )
    extra_stats = {}
    if "route" in batch:
        route = batch["route"]
        # A switch is a new command, not necessarily a successful waypoint hit.
        changed = route[..., 5] != batch["next_route"][..., 5]
        extra_stats.update(
            field_width_m=2 * task.half_width, waypoint_switches=int(changed.sum()),
            waypoint_abs_y_m=float(route[..., 1].abs().mean()),
            waypoint_left_share=float((route[..., 1] > route[..., 4]).float().mean()),
            waypoint_hit_count=int((changed & (info["route_distance_m"] < REACHED)).sum()),
            **{k: float(v.mean()) for k, v in info.items() if k.startswith("route_")},
        )
    if "wheel_params" in batch:
        params = batch["wheel_params"]
        extra_stats.update(
            floor_mu_mean=float(params[..., 2].mean()),
            floor_rolling_lever_mm=float(params[..., 3].mean() * 1000),
            command_delay_ms=float(20 * batch["dr_delay"].mean()),
            observation_delay_ms=float(20 * batch["dr_obs_delay"].float().mean()),
        )
    return dict(
        **extra_stats,
        reward=batch["reward"].mean().item(),
        ik_valid_rate=info["ik_valid"].float().mean().item(),
        residual_rms=info["residual"].square().mean().sqrt().item(),
        proximity_cost=info["proximity_cost"].mean().item(),
        survival_reward=info["survival_reward"].mean().item(),
        progress_reward=info["progress_reward"].mean().item(),
        clock_reward=info["clock_reward"].mean().item(),
        touchdown_reward=info["touchdown_reward"].mean().item(),
        touchdown_count=int(td.sum()),
        per_foot=td.sum((0, 1)).tolist(),
        field_landings=int(landed.sum()),
        field_target_error_cm=rate(100 * info["error"], landed & info["target_valid"]),
        target_guard_stops=int(info["target_blocked"].sum()) if "target_blocked" in info else 0,
        field_precise_rate=rate(good, landed),
        field_toy_rate=rate(info["foot_toy"], landed),
        toy_contact_steps=int(info["toy_hit"].sum()),
        falls=int(info["fall"].sum()),
        goals=int(info["goal"].sum()),
        outside=int(info["outside"].sum()),
        gait_agreement=info["sync"].mean().item(),
        forward_mps=batch["next_s"][2][..., 0].mean().item(),
        **wheel_statistics(batch),
        **precision,
        **gait,
    )


def save(out, state):
    # Never expose a partially written checkpoint to a concurrent download.
    tmp = out / (".tmp-%s.pt" % os.getpid())
    try:
        torch.save(state, tmp)
        tmp.replace(out / "latest.pt")
    finally:
        tmp.unlink(missing_ok=True)


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--iters", "--iterations", type=int, default=10, help="additional updates")
    p.add_argument("--rollout", type=int, default=40)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--toys", type=int, default=112)
    p.add_argument("--frequency", type=float, default=1.65)
    p.add_argument("--duty", type=float, default=0.60)
    p.add_argument("--speed", type=float, default=0.20)
    p.add_argument("--lift", type=float, default=0.079)
    p.add_argument("--wheel-kd", type=float, default=0.5)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--horizon", type=int, choices=(32,), default=32)
    p.add_argument("--noise", type=float, default=0.075)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--resume", type=Path)
    p.add_argument("--start-line-only", action="store_true")
    from t1.warmup import Warmup
    Warmup.add_options(p)
    args = p.parse_args()
    if min(args.num_envs, args.iters, args.rollout, args.save_every, args.horizon, args.hidden) < 1:
        p.error("counts and intervals must be positive")
    return args


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("format") != "qyro_t1_tgi_v1":
        raise ValueError("Unexpected checkpoint format")
    if ck["source"] != source_hash():
        print("Source files changed since checkpoint. Check model compatibility.", flush=True)
    # Old checkpoints predate dense terrain patches and the latched target.
    ck["task"].setdefault("precision", ck["learner"]["policy"]["extra_norm.mean"].numel() == 340)
    return ck


def main():
    from t1.warmup import TrainingPhases, Warmup
    args = options()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Select a GPU runtime.")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    ck = load(args.resume) if args.resume else None
    warmup = Warmup.resolve(args, ck)
    phases = TrainingPhases(warmup)
    if (args.out / "latest.pt").exists() and not ck:
        # Preserve the last checkpoint and log from a prior independent run.
        archive = args.out / f"previous-{time.time_ns()}"
        archive.mkdir()
        for filename in ("latest.pt", "metrics.jsonl"):
            f = args.out / filename
            if f.exists():
                f.rename(archive / filename)
    cfg = {k: getattr(args, k) for k in ("seed", "toys", "frequency", "duty", "speed", "lift")}
    cfg["precision"] = True
    start = 0
    if ck:
        if not ck["task"]["precision"]:
            raise ValueError("Use the original revision to resume a 5x5 checkpoint")
        cfg = ck["task"]
        args.hidden, args.wheel_kd = ck["hidden"], ck["wheel_kd"]
        start = ck["iteration"]
        torch.set_rng_state(ck["rng"])
        if args.device.startswith("cuda") and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"], args.device)
    print(
        f"mjlab {args.device}  n={args.num_envs}  task={cfg}  wheel_kd={args.wheel_kd}  resume_iter={start}",
        flush=True,
    )
    task = Task(args.device, **cfg, reward_profile="legacy")
    env = Simulator(
        task, args.num_envs, args.device, args.wheel_kd, mixed_start=not args.start_line_only
    )
    agent = Learner(task, args.device, args.hidden, args.horizon)
    if ck:
        agent.load_state_dict(ck["learner"])
    digest = source_hash()
    for it in range(start + 1, start + args.iters + 1):
        begin = time.monotonic()
        switch = it == warmup.wm_only_iters + 1 and it > start + 1
        if switch:
            env.reset()
        prefill = phases.begin(agent, it, reset=switch)
        rows, infos = [], []
        for _ in range(args.rollout + prefill):
            a = agent.act(env.state(), env.prev, env.phase, env.held, remaining=env.remaining, noise_std=args.noise)
            row, info = env.step(a)
            rows.append(row)
            infos.append(info)
        batch = stack(rows)
        metrics = statistics(task, batch, stack(infos))
        losses = phases.update(agent, batch)
        if not all(math.isfinite(v) for v in losses.values() if isinstance(v, (int, float))):
            raise FloatingPointError(f"nonfinite training metrics: {losses}")
        record = dict(
            iteration=it,
            elapsed_s=round(time.monotonic() - begin, 3),
            steps=len(rows) * args.num_envs,
            source=digest,
            **metrics,
            **losses,
        )
        line = json.dumps(record, allow_nan=False)
        print(line, flush=True)
        with (args.out / "metrics.jsonl").open("a") as f:
            f.write(line + "\n")
        if it % args.save_every == 0 or it == start + args.iters:
            save(
                args.out,
                dict(
                    format="qyro_t1_tgi_v1",
                    task=cfg,
                    learner=agent.state_dict(), warmup=asdict(warmup),
                    hidden=args.hidden,
                    iteration=it,
                    wheel_kd=args.wheel_kd,
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(args.device)
                    if args.device.startswith("cuda")
                    else None,
                    source=digest,
                    record=record,
                ),
            )
    print(f"Saved {args.out / 'latest.pt'} at iteration {it}", flush=True)


if __name__ == "__main__":
    main()
