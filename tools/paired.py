"""Evaluate a zero-residual gait and T1 checkpoints on paired 0/0.5 starts.

One episode per JSONL row. B measures the committed world target. A, A1 and
reference measure the original post-step reward target only for diagnostics.
Ground XY is the centre of vertical load on the first loaded floor substep
within the accepted control interval. Keep post-step FK separately.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from qyro_t1.contacts import DEFAULT_LIMIT_N
from t1.domain import add_option, manifest

LEGS = ("FL", "FR", "RL", "RR")


def ground_xy(legs, points):
    """Reduce the solver's valid floor contacts to four centres of load per lane."""
    geom = legs.geom.long().clamp(0, len(legs.groups) - 1)
    a, b = legs.groups[geom].unbind(-1)
    foot = torch.maximum(a, b)
    valid = ((legs.ids < legs.count[0]) & (torch.minimum(a, b) == -1)
             & (foot >= 0) & (foot < 4) & (legs.world >= 0) & (legs.world < legs.n))
    index = legs.world.long().clamp(0, legs.n - 1) * 4 + foot.clamp(0, 3)
    z = legs.wrench[:, 2]
    weight = torch.where(b >= 0, z, -z).clamp_min(0).masked_fill(~valid, 0.0)
    weighted_xy = points[:, :2].masked_fill(~valid[:, None], 0.0) * weight[:, None]
    values = z.new_zeros(legs.n * 4, 3)
    values.index_add_(0, index.long(), torch.cat((weighted_xy, weight[:, None]), -1))
    values = values.view(legs.n, 4, 3)
    return values[..., :2] / values[..., 2:].clamp_min(1e-9), values[..., 2] > 2.0


def recorder(env, legs, steps, record):
    import warp as wp
    from tools.eval_trace import EvalPhysics

    class PairedPhysics(EvalPhysics):
        def begin_step(self, live, action):
            super().begin_step(live, action)
            self.ground = action.new_full((legs.n, 4, 2), float("nan"))
            self.substep = action.new_zeros((legs.n, 4), dtype=torch.int32)

        def sample_forces(self):
            result = super().sample_forces()
            xy, loaded = ground_xy(legs, self.points)
            first = (self.substep == 0) & loaded
            self.ground = torch.where(first[..., None], xy, self.ground)
            self.substep.masked_fill_(first, legs.substep)
            return result

    physics = PairedPhysics(env, legs, steps, record=record)
    physics.points = wp.to_torch(env.sim.wp_data.contact.pos)
    return physics


def frame(legs, physics, locked):
    b, info = legs.transition, legs.info
    after = b["next_s"]
    if locked:
        target = b["plan_goal_w"][..., :2]
        valid, plan_id = b["plan_valid"], b["plan_plan_id"]
        td, missed, timing = (info["plan_" + k] for k in ("touchdown", "missed", "time_error"))
    else:
        target, valid = legs.task.safe_target(*after[:2])
        td = info["touchdown"]
        missed = torch.zeros_like(td)
        plan_id = torch.full_like(td, -1, dtype=torch.long)
        timing = torch.full_like(legs.contact, float("nan"))
    return dict(
        goal_xy_w_m=target.masked_fill(~valid[..., None], float("nan")),
        plan_id=plan_id, goal_valid=valid, ground_xy_w_m=physics.ground,
        ground_substep=physics.substep, foot_proxy_xy_w_m=legs.task.feet(after)[..., :2],
        accepted_td=td & valid & ~info["foot_toy"], foot_toy=info["foot_toy"],
        missed=missed, td_time_error_s=timing.masked_fill(~td, float("nan")),
    )


def percentile(values, q):
    return float(np.percentile(values, q)) if len(values) else None


def landings(frames, lane, locked):
    """Only compare actual, accepted touchdowns. Count missed or censored plans separately."""
    data = {k: torch.stack([r[k][lane] for r in frames]).cpu().numpy() for k in frames[0]}
    timed = data["accepted_td"]
    use = timed & (data["ground_substep"] > 0)
    by_leg = {}
    hits = []
    for j, leg in enumerate(LEGS):
        committed = data["plan_id"][data["goal_valid"][:, j], j]
        count = len(np.unique(committed)) if locked else None
        missed = int(data["missed"][:, j].sum()) if locked else None
        touchdowns = int(timed[:, j].sum())
        samples = np.flatnonzero(use[:, j])
        goals = data["goal_xy_w_m"][samples, j]
        actual = data["ground_xy_w_m"][samples, j]
        proxy = data["foot_proxy_xy_w_m"][samples, j]
        err = np.linalg.norm(actual - goals, axis=-1)
        times = data["td_time_error_s"][samples, j] if locked else []
        by_leg[leg] = dict(
            committed=count, missed=missed,
            pending_at_end=count - missed - touchdowns if locked else None,
            touchdowns=touchdowns, measured=len(samples),
            error_p50_m=percentile(err, 50), error_p95_m=percentile(err, 95),
            abs_time_error_p95_s=percentile(np.abs(times), 95),
        )
        for k, s in enumerate(samples):
            hits.append(dict(
                step=int(s + 1), substep=int(data["ground_substep"][s, j]), leg=leg,
                plan_id=int(data["plan_id"][s, j]) if locked else None,
                goal_xy_w_m=goals[k].tolist(), actual_xy_w_m=actual[k].tolist(),
                proxy_xy_w_m=proxy[k].tolist(), error_m=float(err[k]),
                time_error_s=float(times[k]) if locked else None,
            ))
    return by_leg, sorted(hits, key=lambda h: (h["step"], h["substep"]))


@torch.no_grad()
def evaluate(args, toys, seed, controller, path):
    import warp as wp
    from mjlab.envs import ManagerBasedRlEnv
    from qyro_t1.registry import env_cfg
    from t1.learner import Learner
    from t1.train import load
    from tools.probes import BODIES

    ck = load(path, allow_planc=True) if path else None
    variant = ck.get("variant", "A") if ck else "A"
    label = f"{variant}:{path.parent.name}/{path.name}@{ck['iteration']}" if ck else "reference"
    cfg = env_cfg(play=True, limit_n=args.limit_n, seed=seed, toys=toys,
                  dr_profile=args.dr_profile, continue_on_contact=args.continue_on_contact)
    cfg.scene.num_envs = 2
    # This evaluator obtains the action directly from the checkpoint.
    cfg.observations = {}
    cfg.episode_length_s = args.steps * 0.02
    cfg.seed = seed
    env = ManagerBasedRlEnv(cfg, device=args.device)
    physics = None
    try:
        legs = env.action_manager.get_term("legs")
        legs.set_variant(variant)
        agent = None
        if ck:
            if ck["wheel_kd"] != legs.kd or any(
                ck["task"][k] != legs.settings[k] for k in ("frequency", "speed", "lift", "duty")
            ):
                raise ValueError(f"Gait or damping mismatch for {path}")
            agent = Learner(legs.task, args.device, ck["hidden"])
            agent.load_state_dict(ck["learner"])
            if agent.legacy:
                raise ValueError("Paired PLANC evaluation requires a 170D checkpoint")
        env.reset()
        legs.phase[:] = legs.phase.new_tensor([0., .5])
        metadata = {} if args.dr_profile == "off" else {
            "domain": manifest(env, args.dr_profile, seed, toys, evaluation=True)
        }
        live = torch.ones(2, dtype=torch.bool, device=args.device)
        frames = []
        physics = recorder(env, legs, args.steps, args.trace_dir is not None)
        if agent:
            physics.capture_policy(agent, 0)
        for step in range(1, args.steps + 1):
            state = legs.state()
            plan = legs.decision(state)
            action = agent.act(state, legs.prev, legs.phase, plan) if agent else torch.zeros_like(legs.prev)
            physics.begin_step(live, action)
            with wp.ScopedDevice(env.sim.wp_device):
                _, _, terminated, timeout, _ = env.step(action)
            b, info = legs.transition, legs.info
            values = frame(legs, physics, variant == "B")
            frames.append(values)
            if args.trace_dir:
                physics._record(physics.controls, **values)
            physics.finish_step(b, info)
            stop = live & (terminated | timeout | (step == args.steps))
            for lane in stop.nonzero(as_tuple=True)[0].tolist():
                event = physics.events.get(lane, {})
                body = event.get("body", -1)
                reason = next((k for k in ("toy_termination", "target_blocked", "fall", "outside", "goal")
                               if bool(info[k][lane])), "timeout")
                stats, hits = landings(frames, lane, variant == "B")
                count = int(info["episode_toy_events"][lane]) if args.continue_on_contact else int(bool(event))
                x = float(b["next_s"][0][lane, 0])
                peak = "episode_peak_toy_force_n" if args.continue_on_contact else "peak_toy_force_n"
                row = dict(
                    **metadata, controller=label, controller_index=controller,
                    variant=variant if ck else "reference", seed=seed, toys=toys, phase=lane * .5,
                    steps=step, limit_n=args.limit_n, continue_on_contact=args.continue_on_contact,
                    reason=reason, fall=bool(info["fall"][lane]), goal=reason == "goal",
                    clean_goal=reason == "goal" and count == 0, x_m=x, toy_events=count,
                    first_body=BODIES[body] if body >= 0 else None,
                    first_substep=event.get("first_substep"), first_toy=event.get("first_toy"),
                    first_force_n=event.get("first_force_n", 0.), first_time_s=event.get("first_time_s"),
                    peak_force_n=float(info[peak][lane]), first_distance_m=event.get("first_distance_m"),
                    target_source="committed_world" if variant == "B" else "post_step_diagnostic",
                    by_leg=stats, landings=hits,
                )
                if args.continue_on_contact:
                    row["toy_contact_s"] = float(info["episode_toy_contact_s"][lane])
                    row["unique_toys"] = int(info["episode_unique_toys"][lane])
                if args.trace_dir:
                    name = f"toy-{toys:03d}-seed-{seed}-controller-{controller}-lane-{lane}.npz"
                    leg = LEGS[body % 4] if 0 <= body < 12 else "base" if body == 12 else None
                    row["pre_event"] = physics.write(args.trace_dir / name, lane, step, row["first_time_s"], leg)
                    row["trace_file"] = name
                yield row
            live &= ~stop
            if not live.any():
                break
    finally:
        if physics is not None:
            physics.close()
        env.close()


def summaries(rows):
    from t1.course import FINISH
    groups = defaultdict(list)
    for row in rows:
        for phase in ("all", row["phase"]):
            groups[row["toys"], row["controller_index"], phase].append(row)
    for (toys, controller, phase), group in groups.items():
        n = len(group)
        distance = sum(min(max(r["x_m"], 0.), FINISH + .22) for r in group)
        count = sum(r["toy_events"] for r in group)
        peaks = [r["peak_force_n"] for r in group]
        by_leg = {}
        for leg in LEGS:
            measured = [h["error_m"] for r in group for h in r["landings"] if h["leg"] == leg]
            by_leg[leg] = dict(measured=len(measured), error_p95_m=percentile(measured, 95))
        yield dict(
            toys=toys, controller=group[0]["controller"], controller_index=controller, phase=phase,
            target_source=group[0]["target_source"], episodes=n,
            goal_rate=sum(r["goal"] for r in group) / n,
            clean_goal_rate=sum(r["clean_goal"] for r in group) / n,
            reasons=Counter(r["reason"] for r in group),
            first_body=Counter(r["first_body"] for r in group if r["first_body"] is not None),
            mean_x_m=sum(r["x_m"] for r in group) / n, toy_events_per_episode=count / n,
            toy_events_per_net_m=count / distance if distance else None,
            peak_p50_n=percentile(peaks, 50), peak_p95_n=percentile(peaks, 95), by_leg=by_leg,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--toys", nargs="+", type=int, default=[0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[101])
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--limit-n", type=float, default=DEFAULT_LIMIT_N)
    parser.add_argument("--continue-on-contact", action="store_true")
    parser.add_argument("--checkpoint", nargs="+", type=Path, default=[],
                        help="Compare these 170D checkpoints with the zero-residual gait")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file for episodes")
    parser.add_argument("--trace-dir", type=Path, help="Optional new directory for per-lane NPZ traces")
    add_option(parser, evaluation=True)
    args = parser.parse_args()
    if not 1 <= args.steps <= 900 or any(not 0 <= n <= 128 for n in args.toys):
        parser.error("Use 1..900 steps and 0..128 toys")
    if len(set(args.toys)) != len(args.toys) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct toy counts and distinct layout seeds")
    if not 0 <= args.limit_n < float("inf"):
        parser.error("The force threshold must be finite and nonnegative")
    torch.set_num_threads(2)
    summary = args.output.with_name(args.output.stem + "-summary.json")
    for path in (args.output, summary, args.trace_dir):
        if path is not None and path.exists():
            raise FileExistsError(f"Select a fresh evaluation path: {path}")
    if args.trace_dir:
        args.trace_dir.mkdir(parents=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with args.output.open("x") as out:
        for toys in args.toys:
            for seed in args.seeds:
                for index, checkpoint in enumerate([None, *args.checkpoint]):
                    for row in evaluate(args, toys, seed, index, checkpoint):
                        print(json.dumps(row, allow_nan=False), file=out, flush=True)
                        rows.append(row)
                        print(row["controller"], toys, seed, row["phase"], row["reason"], row["x_m"], flush=True)
    with summary.open("x") as out:
        json.dump(dict(continue_on_contact=args.continue_on_contact, limit_n=args.limit_n,
                       dr_profile=args.dr_profile, groups=list(summaries(rows))), out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
