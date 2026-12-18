"""Score frozen one-step toy hazards on paired, fixed-start simulation episodes.

Only the WM forecast uses inputs available before the step. The oracle substitutes
the simulator's pre-reset successor to diagnose the effect of WM prediction error.
"""

import argparse
import math
import json
from pathlib import Path
from statistics import fmean

import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv

from qyro_t1.contacts import DEFAULT_LIMIT_N
from qyro_t1.registry import KD, TASK, env_cfg
from t1 import wheel_dynamics
from t1.domain import add_option, manifest
from t1.learner import Learner
from t1.sim import DT, SUBSTEPS, replay_waypoint_mode
from t1.train import load
from t1.world_reference import limit_action
from tools.probes import BODIES


def calibration(logits, gap, hits):
    """Step-weighted scores with half-open bins; gap is the nearest swept proxy in m."""
    logits, y = logits.double(), hits.double()
    prob = logits.sigmoid()

    def stats(mask):
        n = int(mask.sum())
        return dict(steps=n, positives=int(y[mask].sum()),
                    rate=y[mask].mean().item() if n else None,
                    mean_probability=prob[mask].mean().item() if n else None)

    def bins(x, edges):
        group = torch.bucketize(x.contiguous(), x.new_tensor(edges), right=True)
        return [dict(lower=lo, upper=hi, **stats(group == i))
                for i, (lo, hi) in enumerate(zip([None, *edges], [*edges, None]))]

    # Use log odds directly so confident errors do not saturate in float32.
    loss = torch.nn.functional.softplus(torch.where(hits, -logits, logits))
    return dict(
        **stats(torch.ones_like(hits)),
        brier=(prob - y).square().mean().item(), bce=loss.mean().item(),
        # Descriptive lower bound for a constant predictor on this sample.
        constant_rate_brier=y.var(unbiased=False).item(),
        mean_probability_on_hits=prob[hits].mean().item() if hits.any() else None,
        probability_bins=bins(prob, [.001, .01, .05, .10, .25, .50, .75, .90]),
        gap_bins_m=bins(gap, [0., .005, .010, .020, .040, .080]) if gap is not None else [],
    )


def check_checkpoint(ck, limit_n):
    if "toy_risk" not in ck["learner"]:
        raise ValueError("This checkpoint has no trained toy_risk head")
    if ck.get("toy_limit_n") != limit_n:
        raise ValueError("Use the same --limit-n as the training checkpoint")
    if (ck["wheel_kd"] != KD or ck["task"].get("gait", "trot") != "trot"
            or any(ck["task"][k] != TASK[k] for k in ("frequency", "speed", "lift", "duty"))):
        raise ValueError("Checkpoint gait or damping mismatch")


def _score(agent, state, successor):
    _, gaps = agent.task.path_clearance(state, successor, grouped=True)
    # Calibration uses raw probabilities, never the policy's warm-up multiplier.
    return agent.models["toy_risk"](gaps), gaps.amin(-1)


@torch.no_grad()
def evaluate_seed(args, ck, seed):
    mode = replay_waypoint_mode(ck, getattr(args, "waypoint_mode", None))
    cfg = env_cfg(
        play=True, limit_n=args.limit_n, seed=seed, toys=args.toys,
        dr_profile=args.dr_profile, waypoint_mode=mode,
    )
    cfg.scene.num_envs = 2
    cfg.episode_length_s = math.nextafter(args.steps * DT, 0.)
    env = ManagerBasedRlEnv(cfg, device=args.device)
    try:
        legs = env.action_manager.get_term("legs")
        agent = Learner(legs.task, args.device, ck["hidden"])
        agent.load_state_dict(ck["learner"])
        if not getattr(agent, "wheel_wm_available", True):
            raise ValueError("WM calibration requires a wheel_wm_version=1 checkpoint")
        for model in agent.models.values():
            model.eval()
        env.reset()
        domain = (manifest(env, args.dr_profile, seed, args.toys, evaluation=True)
                  if args.dr_profile != "off" else None)
        legs.phase[:] = legs.phase.new_tensor([0., .5])
        if args.dr_profile == "deploy":
            legs.sync_target()
        live = torch.ones(2, dtype=torch.bool, device=args.device)
        samples, episodes = [], []
        for step in range(1, args.steps + 1):
            state = legs.state()
            # Zero residuals replay the same Trot trajectory for different heads.
            if args.controller == "reference":
                action = torch.zeros_like(legs.prev)
            else:
                observed = legs.policy_state() if args.dr_profile == "deploy" else state
                route = {"route": legs.route} if mode == "fan" else {}
                action = agent.act(observed, legs.prev, legs.phase, legs.held, remaining=legs.remaining, **route)
            action = limit_action(legs.task, legs.task.advance(legs.phase), action)
            if args.toys:
                terrain, geo = legs.task.wm_inputs(state)
                wm_action = action
                if args.dr_profile == "deploy":
                    geo = wheel_dynamics.with_episode(geo, legs.dynamics.wheel_params())
                    wm_action = wheel_dynamics.effective_action(
                        legs.task, action, legs.phase, legs.feedback.previous_target,
                        legs.feedback.cmd_ticks[:, None] / SUBSTEPS,
                    )
                predicted, *_ = agent.wm.step_full(state, terrain, wm_action, legs.prev, legs.phase, geo)
                forecast = _score(agent, state, predicted)
            else:
                forecast = (legs.phase.new_full((2,), -torch.inf), torch.zeros_like(legs.phase))
            with wp.ScopedDevice(env.sim.wp_device):
                _, _, terminated, timeout, _ = env.step(action)
            b, info = legs.transition, legs.info
            oracle = _score(agent, b["s"], b["next_s"]) if args.toys else forecast
            # Include the terminal interval exactly once, then ignore the reset lane.
            samples.append(torch.stack((*forecast, *oracle, info["toy_termination"].float()), -1)[live])
            stop = live & (terminated | timeout | (step == args.steps))
            for i in stop.nonzero(as_tuple=True)[0].tolist():
                reason = next((k for k in ("toy_termination", "target_blocked", "fall", "outside", "goal")
                               if bool(info[k][i])), "timeout")
                substep = int(info["first_toy_substep"][i])
                body = int(info["first_toy_body"][i])
                episodes.append(dict(
                    seed=seed, phase=i * .5, steps=step, reason=reason, x_m=float(b["next_s"][0][i, 0]),
                    first_body=BODIES[body] if body >= 0 else None, first_substep=substep or None,
                    first_force_n=float(info["first_toy_force_n"][i]),
                    first_wm_probability=float(forecast[0][i].sigmoid()) if substep else None,
                    first_wm_gap_m=float(forecast[1][i]) if substep else None,
                    first_oracle_gap_m=float(oracle[1][i]) if substep else None,
                    first_time_s=((step - 1) * SUBSTEPS + substep - 1) * env.physics_dt if substep else None,
                ))
            live &= ~stop
            if not live.any():
                break
        return torch.cat(samples).cpu(), episodes, domain
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--controller", choices=("policy", "reference"), default="policy",
                        help="Use reference to score different heads on the same zero-residual Trot")
    parser.add_argument("--toys", type=int, default=16)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--limit-n", type=float, default=DEFAULT_LIMIT_N)
    parser.add_argument("--waypoint-mode", choices=("straight", "fan"),
                        help="Override the checkpoint waypoint mode")
    add_option(parser, evaluation=True)
    args = parser.parse_args()
    if not 0 <= args.toys <= 128 or not 1 <= args.steps <= 900 or len(args.seeds) != len(set(args.seeds)):
        parser.error("Use 0–128 toys, 1–900 steps and distinct seeds")
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    ck = load(args.checkpoint)
    check_checkpoint(ck, args.limit_n)
    samples, episodes, domains = [], [], []
    for seed in args.seeds:
        data, rows, domain = evaluate_seed(args, ck, seed)
        samples.append(data)
        episodes.extend(rows)
        if domain is not None:
            domains.append(domain)
    wm, wm_gap, oracle, oracle_gap, labels = torch.cat(samples).unbind(-1)
    times = [e["first_time_s"] for e in episodes if e["first_time_s"] is not None]
    report = dict(
        controller=args.controller, checkpoint=args.checkpoint.name, iteration=ck["iteration"], checkpoint_seed=ck["task"]["seed"],
        training_toy_risk=ck["record"]["toy_risk"], training_reward_profile=ck["record"]["reward_profile"],
        training_positives=int(ck["learner"]["toy_risk"]["positives"]),
        training_negatives=int(ck["learner"]["toy_risk"]["negatives"]),
        training_risk_mix=ck["record"].get("risk_mix", 0.0),
        toys=args.toys, seeds=args.seeds, limit_n=args.limit_n, max_steps=args.steps,
        waypoint_mode=replay_waypoint_mode(ck, args.waypoint_mode),
        dr_profile=args.dr_profile, domains=domains, episodes=episodes,
        mean_x_m=fmean(e["x_m"] for e in episodes), mean_first_time_s=fmean(times) if times else None,
        forward_mps=sum(e["x_m"] for e in episodes) / (DT * len(labels)),
        wm=calibration(wm, wm_gap if args.toys else None, labels.bool()),
        oracle=calibration(oracle, oracle_gap if args.toys else None, labels.bool()),
    )
    result = json.dumps(report, allow_nan=False, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        f.write(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
