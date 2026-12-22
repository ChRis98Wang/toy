"""Offline Isaac Lab 3.1 / TGI open-loop impulse-response check.

The first checkpoint supplies the trajectory. At --offset, perturb one combined
action coordinate by +/- eps. Replay all later commands unchanged. For each
checkpoint compare the WM action derivative to the same central difference.
Outputs are per unit of encoded action. This does not differentiate the Actor.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def sensitivity(agent, row, actions, axis, horizons, actuated):
    """Use first-order VJPs only (custom CUDA kernels need no double backward)."""
    s, phase, previous = row["s"], row["phase"], row["prev_action"]
    target = row["dr_prev_target"]
    perturb = torch.zeros((), device=phase.device, requires_grad=True)
    direction = torch.zeros_like(actions[0])
    direction[0, axis] = 1.
    result = {}
    for i, action in enumerate(actions, 1):
        if i == 1:
            action = action + perturb * direction
        s = agent.predict_transition(s, action, previous, phase, row, target)
        phase = agent.task.advance(phase)
        # Reconstruct the command history, including its derivative at step 2.
        previous, target = action, agent.task.targets(phase, action)
        if i in horizons:
            out = torch.cat((s[5][0, actuated], s[2][0, :1]))
            result[i] = np.array([
                float(torch.autograd.grad(y, perturb, retain_graph=True, allow_unused=True,
                                          materialize_grads=True)[0]) if y.requires_grad else 0.
                for y in out.unbind()
            ])
    return result


def score(ref, wm):
    """Do not pool m/s and rad/s; report zero-response norms without a fake cosine."""
    q, p = ref[:-1], wm[:-1]
    nq, npred = float(np.linalg.norm(q)), float(np.linalg.norm(p))
    return dict(
        sim_leg_norm=nq, wm_leg_norm=npred,
        leg_cosine=float(q @ p / (nq * npred)) if min(nq, npred) > 1e-8 else None,
        leg_l2_error=float(np.linalg.norm(q - p)),
        vx_abs_error=float(abs(ref[-1] - wm[-1])),
    )


def summarize(rows):
    buckets = defaultdict(list)
    for r in rows:
        for label in ("all", r["strength"], f'delay_{r["delay_ms"]}ms',
                      "kp_lt_80" if r["kp"] < 80. else "kp_ge_80",
                      "mu_le_1.5" if r["mu"] <= 1.5 else "mu_gt_1.5"):
            buckets[r["model"], r["horizon"], label].append(r)
    result = []
    for (model, horizon, label), group in sorted(buckets.items()):
        valid = [r["score"] for r in group if not r["excluded"]]
        medians = {}
        for key in valid[0] if valid else ():
            values = [m[key] for m in valid if m[key] is not None]
            medians[key] = float(np.median(values)) if values else None
        result.append(dict(
            model=model, horizon=horizon, bucket=label, samples=len(group), valid=len(valid),
            cosine_samples=sum(m["leg_cosine"] is not None for m in valid),
            excluded=dict(Counter(r["excluded"] for r in group if r["excluded"])), median=medians,
        ))
    return result


def record_step(env, action):
    """Observe all five solver ticks via the collector's normal force decoder."""
    import warp as wp
    from t1.physics_context import N_ACT, PD_DIM

    legs = env.legs
    real_sample = legs.sample_forces
    contacts, saturated = [], []
    low, high = legs.dynamics.physics_context()[0, 3 * N_ACT:PD_DIM].view(2, N_ACT).cpu().numpy()

    def sample():
        forces = real_sample()
        # Ignore ordering of parallel contacts, retain their multiplicity.
        contacts.append(sorted(legs.geom[:int(legs.count[0])].tolist()))
        force = wp.to_torch(env.sim.wp_data.actuator_force)[0].cpu().numpy()
        saturated.append(((force >= high).astype(int) - (force <= low).astype(int)).tolist())
        return forces

    legs.sample_forces = sample
    try:
        env.step(action)
    finally:
        del legs.sample_forces
    row = legs.transition
    if len(contacts) != env.cfg.decimation:
        raise RuntimeError("Did not observe every physics tick")
    return row, (contacts, row["next_contact"].tolist(), row["wheel_toy_hit"].tolist()), saturated


@torch.no_grad()
def rollout(args, seed, actor_ck, commands=None, sign=0):
    from qyro_t1.lab_env import LabEnv
    from t1.learner import Learner
    from t1.robot import ACTUATED_INDICES

    cfg = SimpleNamespace(device=args.device, num_envs=1, gait=actor_ck["task"]["gait"],
                          adaptive_speed=actor_ck.get("record", {}).get("adaptive_speed", False),
                          toy_shapes=actor_ck.get("record", {}).get("toy_shapes", "classic"),
                          teacher_speed=actor_ck["task"]["speed"],
                          finish_lead_m=actor_ck.get("record", {}).get("finish_lead_m", .15),
                          fan_fov_deg=actor_ck.get("record", {}).get("fan_fov_deg", 112),
                          lab_task=actor_ck.get("lab_task", "cat-waypoint-risk"), backend="isaaclab", lab_graph=False,
                          physics_wm="timed", dr_profile="deploy", waypoint_mode="fan",
                          continue_on_contact=True, limit_n=.5)
    torch.manual_seed(seed)
    env = LabEnv(cfg, seed, args.toys, warming=False)
    try:
        legs = env.legs
        task = legs.task
        legs.agent = actor = Learner(task, args.device, actor_ck["hidden"])
        if commands is None:
            actor.load_state_dict(actor_ck["learner"])
            for model in actor.models.values():
                model.eval()
        task.physics_wm = True
        # Reset after all network initialization to match phase RNG exactly.
        torch.manual_seed(seed)
        env.reset()
        axis = seed % 12 if args.axis is None else args.axis
        run = SimpleNamespace(task=task, axis=axis, commands=[], values=[], modes=[], clips=[],
                              done=False, start=None, clipped=False)
        length = args.offset + max(args.horizons) if commands is None else len(commands)
        for t in range(length):
            if commands is None:
                action = actor.act(legs.policy_state(), legs.prev, legs.phase, legs.held,
                                   remaining=legs.remaining, route=legs.route)
            else:
                action = commands[t].clone()
                if t == args.offset:
                    action[0, axis] += sign * args.eps
            if t < args.offset:
                env.step(action)
                row = legs.transition
            else:
                row, contacts, saturated = record_step(env, action)
                if t == args.offset:
                    run.start = row
                    run.clipped = abs(float((row["action"] - action)[0, axis])) > 1e-6
                s = row["next_s"]
                run.values.append(torch.cat((s[5][0, ACTUATED_INDICES], s[2][0, :1])).double().cpu().numpy())
                run.modes.append(contacts)
                run.clips.append(saturated)
            run.commands.append(row["action"].clone())
            if bool(row["done"].item()):
                run.done = True
                break
        return run
    finally:
        env.close()


def exclusion(runs, h):
    if any(len(run.values) < h or (len(run.values) == h and run.done) for run in runs):
        return "terminal"
    base = runs[0]
    if any(run.clipped for run in runs):
        return "action_clipped"
    for run in runs[1:]:
        for key in ("phase", "prev_action", "dr_prev_target", "dr_physics", "dr_delay", "wheel_params"):
            if not torch.equal(run.start[key], base.start[key]):
                return "replay_mismatch"
        if not all(torch.equal(a, b) for a, b in zip(run.start["s"], base.start["s"])):
            return "replay_mismatch"
        if run.modes[:h] != base.modes[:h]:
            return "contact_switch"
        if run.clips[:h] != base.clips[:h]:
            return "saturation_switch"
    return None


def probe(args, seed, checkpoints):
    from t1.learner import Learner
    from t1.robot import ACTUATED_INDICES

    base = rollout(args, seed, checkpoints[0])
    runs = [base]
    if base.start is None:
        return []
    runs.extend(rollout(args, seed, checkpoints[0], base.commands, sign) for sign in (-1, 1))
    row, result = base.start, []
    common = dict(seed=seed, axis=base.axis, kp=float(row["dr_physics"][0, base.axis]),
                  kd=float(row["dr_physics"][0, 12 + base.axis]),
                  strength="weak" if row["dr_intensity"].item() < .5 else "full",
                  delay_ms=round(20 * row["dr_delay"].item()), mu=float(row["wheel_params"][0, 2]))
    exclusions = {h: exclusion(runs, h) for h in args.horizons}
    smooth = [h for h in args.horizons if not exclusions[h]]
    for idx, ck in enumerate(checkpoints):
        agent = Learner(base.task, args.device, ck["hidden"])
        agent.load_state_dict(ck["learner"])
        if not agent.wm_available:
            raise ValueError("Expected a checkpoint containing a trained wheel WM")
        agent.wm.requires_grad_(False).eval()
        pred = sensitivity(agent, row, base.commands[args.offset:args.offset + max(smooth, default=0)],
                           base.axis, smooth, ACTUATED_INDICES)
        for h in args.horizons:
            item = dict(**common, model=idx, mode=agent.physics_mode, horizon=h, excluded=exclusions[h])
            if not item["excluded"]:
                ref = (runs[2].values[h - 1] - runs[1].values[h - 1]) / (2 * args.eps)
                if np.isfinite(ref).all() and np.isfinite(pred[h]).all():
                    item.update(sim=ref.tolist(), wm=pred[h].tolist(), score=score(ref, pred[h]))
                else:
                    item["excluded"] = "nonfinite"
            result.append(item)
    return result


@contextmanager
def probe_stream(device):
    """Use the same Warp and Torch stream for CUDA, without graph capture."""
    if torch.device(device).type == "cuda":
        import warp as wp

        wp.init()
        with torch.cuda.device(device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
                yield
                stream.synchronize()
    else:
        yield


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(101, 109)))
    p.add_argument("--horizons", nargs="+", type=int, default=[1, 2])
    p.add_argument("--device", default="cpu")
    p.add_argument("--toys", type=int, default=16)
    p.add_argument("--offset", type=int, default=40, help="Nominal controller steps before the impulse")
    p.add_argument("--axis", type=int, choices=range(12), help="Default uses seed modulo 12")
    p.add_argument("--eps", type=float, default=.005)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not math.isfinite(args.eps) or args.eps <= 0 or args.offset < 0 or min(args.horizons) < 1:
        p.error("Need finite positive eps, positive horizons and nonnegative offset")
    if args.offset + max(args.horizons) >= 900 or len(set(args.seeds)) != len(args.seeds):
        p.error("Use distinct seeds and end before the 900-step timeout")
    args.horizons = sorted(set(args.horizons))
    if args.output.exists():
        p.error("Use a new output file")

    from t1.train import load
    from t1.gait import gait_key, teacher_clock_matches
    from t1.world_reference import CONTRACT
    torch.set_num_threads(2)
    checkpoints = [load(path) for path in args.checkpoint]
    for ck in checkpoints:
        if (not teacher_clock_matches(ck["task"]) or gait_key(ck["task"]) != gait_key(checkpoints[0]["task"])
                or ck["learner"].get("action_contract") != CONTRACT
                or ck["wheel_kd"] != .5):
            p.error("Use matching world IK precision checkpoints with wheel damping 0.5")
    rows, early = [], []
    with probe_stream(args.device):
        for seed in args.seeds:
            samples = probe(args, seed, checkpoints)
            if not samples:
                early.append(seed)
            rows.extend(samples)
    result = dict(backend="isaaclab", profile="deploy", driver_checkpoint=0, device=args.device,
                  toys=args.toys, offset=args.offset, eps=args.eps, seeds=args.seeds, horizons=args.horizons,
                  checkpoints=[dict(path=str(path), iteration=ck["iteration"])
                               for path, ck in zip(args.checkpoint, checkpoints)],
                  outputs="12 actuated joint velocities (rad/s), then world vx (m/s), per encoded unit",
                  terminated_before_offset=early, summary=summarize(rows), samples=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    for group in result["summary"]:
        if group["bucket"] == "all":
            print(json.dumps(group, allow_nan=False))
    if not any(not r["excluded"] for r in rows):
        raise SystemExit("No smooth samples; inspect exclusions and retry with more seeds or a shorter prefix")


if __name__ == "__main__":
    main()
