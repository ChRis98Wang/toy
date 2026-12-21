"""Short WM-only identification check on randomized rolling and obstacle contacts.

Uses the local simulation model. The holdout uses a different layout, velocities,
actions and spawn offsets. No policy training, checkpoint writes or curriculum updates.
"""
import argparse
import json
import math
from types import SimpleNamespace

import torch

from t1 import robot
from t1.learner import Learner, WHEEL_WM_VERSION
from t1.sim import Simulator
from t1.task import Task
from t1.train import load, stack


@torch.no_grad()
def collect(seed, n, device):
    torch.manual_seed(seed)
    task = Task(device, seed=seed, toys=16, gait="cat-smooth")
    env = Simulator(task, n, device)
    return _excite(task, env, n, device, lambda a: env.step(a)[0])


@torch.no_grad()
def collect_deploy(seed, n, device):
    """Use Lab's batched per-lane deploy physics and five-tick command history."""
    from qyro_t1.lab_env import LabEnv

    torch.manual_seed(seed)
    args = SimpleNamespace(device=device, num_envs=n, gait="cat-smooth", dr_profile="deploy",
                           continue_on_contact=True, limit_n=.5, waypoint_mode="straight",
                           lab_graph=False, physics_wm="timed")
    lab = LabEnv(args, seed, 16, warming=False)
    try:
        lab.reset()
        def step(action):
            lab.step(action)
            return lab.legs.transition
        return _excite(lab.legs.task, lab.legs, n, device, step)
    finally:
        lab.close()


def _excite(task, env, n, device, step):
    boxes = [t for t in task.toys if t.kind == "box"]
    if not boxes:
        raise ValueError("Choose a layout with at least one box")
    obstacle = max(boxes, key=lambda t: t.h)
    lanes = torch.arange(n, device=device)
    side = lanes % 2
    direction = torch.where(lanes % 4 < 2, 1., -1.)
    # Approach the edge from either side. Keep some flat ground controls.
    feet = task.feet(env.state())[lanes, 2 + side]
    z = .006 * torch.rand(n, device=device) - .004
    gap = .014 * torch.rand(n, device=device) - .004
    reach = (.07**2 - (.07 + z - obstacle.h).clamp_min(0.).square()).sqrt()
    x = obstacle.x - direction * (obstacle.a + reach + gap)
    y = obstacle.y + .02 * (torch.rand_like(x) - .5)
    env.qpos[:, :2] += torch.where((lanes % 5 == 0)[:, None], 0., torch.stack((x, y), -1) - feet[:, :2])
    env.qpos[:, 2] += z - feet[:, 2]
    env.qvel[:, 0] = direction * (.08 + .30 * torch.rand_like(x))
    env.qvel[:, 1] = .04 * torch.randn_like(x)
    env.qvel[:, (15, 19)] = env.qvel[:, :1] / .07 + torch.randn(n, 2, device=device)
    # Cancel the moving IK reference so the probe excites slip around the
    # home pose, independent of the branch's gait frequency and lift.
    home = task.home[list(robot.ACTUATED_INDICES)]
    rows = []
    for _ in range(8):
        hold = (home - task.gait.reference(task.advance(env.phase))) / task.scale
        rows.append(step(hold + .025 * torch.randn(n, 12, device=device)))
    return task, stack(rows)


@torch.no_grad()
def measure(model, task, batch, *, agent=None):
    # One-step predictions on held-out states. No updates to normalizers.
    s = batch["s"]
    def predict(state, index):
        action, prev, phase = (batch[k][index] for k in ("action", "prev_action", "phase"))
        if agent is None:
            terrain, geo = task.wm_inputs(state)
            return model.step_full(state, terrain, action, prev, phase, geo, True)
        dr = {key: batch[key][index] for key in ("dr_delay", "dr_prev_target", "dr_physics", "wheel_params")}
        return agent._transition(state, action, prev, phase, dr, dr["dr_prev_target"],
                                 agent._physics_latent(dr))[0]

    *_, w = predict(s, slice(None))
    toy = batch["wheel_toy_forces"]
    floor = batch["wheel_forces"][..., 0, :] - toy[..., 0, :]
    hit = batch["wheel_toy_hit"]
    lateral = hit[..., 2:]
    if not lateral.any():
        raise ValueError("No measured side contacts. Increase --lanes.")
    spin = (w["speed"] - batch["next_s"][5][..., (9, 13)]).abs()
    tau = (w["torque"] - batch["wheel_torque"]).abs()
    side = (w["force"][..., 3:, :] - toy[..., 2:, :]).norm(dim=-1)
    # Eight-step open loop with recorded actions, excluding any lane reset.
    current = tuple(x[0] for x in s)
    valid = ~batch["done"][:-1].any(0)
    if not valid.any():
        raise ValueError("Every held-out lane reset within eight steps")
    for i in range(8):
        current, *_ = predict(current, i)
    error = current[5][valid][:, (9, 13)] - batch["next_s"][5][-1, valid][:, (9, 13)]
    xyz = current[0][valid] - batch["next_s"][0][-1, valid]
    return dict(
        eight_step_lanes=int(valid.sum()),
        eight_step_wheel_speed_mae_rad_s=float(error.abs().mean()),
        eight_step_base_error_m=float(xyz.norm(dim=-1).mean()),
        transitions=batch["done"].numel(),
        side_hits=int(lateral.sum()),
        supported_hits=int((lateral.any(-1) & (floor[..., 2] > 2.)).sum()),
        speed_mae_rad_s=float(spin.mean()),
        torque_mae_nm=float(tau.mean()),
        ground_force_mae_n=float((w["force"][..., 0, :] - floor).norm(dim=-1).mean()),
        side_force_mae_on_hit_n=float(side[lateral].mean()),
        side_force_zero_baseline_n=float(toy[..., 2:, :].norm(dim=-1)[lateral].mean()),
        side_false_force_n=float(side[~lateral].mean()),
        side_brier=float((w["hit"][..., 2:] - lateral.float()).square().mean()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--lanes", default=64, type=int)
    p.add_argument("--updates", default=40, type=int)
    p.add_argument("--hidden", default=128, type=int)
    p.add_argument("--test-seed", default=2108, type=int)
    p.add_argument("--checkpoint", help="Score an existing T1 wheel WM without updating it")
    p.add_argument("--dr-profile", choices=("off", "deploy"), default="off",
                   help="Use Isaac Lab to score a checkpoint on batched deploy physics")
    args = p.parse_args()
    if args.dr_profile == "deploy" and not args.checkpoint:
        p.error("--dr-profile deploy requires --checkpoint")
    if args.test_seed == 2107:
        p.error("holdout seed must differ from 2107")
    if min(args.lanes, args.updates, args.hidden) <= 0:
        p.error("all sizes must be positive")
    torch.set_num_threads(2)
    if args.checkpoint:
        ck = load(args.checkpoint)
        if ck["learner"].get("wheel_wm_version") != WHEEL_WM_VERSION or ck["wheel_kd"] != .5:
            p.error("Expected a T1 wheel WM with default passive damping")
        if args.dr_profile == "deploy":
            from tools.wm_gradient import probe_stream
            with probe_stream(args.device):
                task, test = collect_deploy(args.test_seed, args.lanes, args.device)
                agent = Learner(task, args.device, hidden=ck["hidden"])
                agent.load_state_dict(ck["learner"])
                agent.wm.eval()
                scores = measure(agent.wm, task, test, agent=agent)
        else:
            if ck["learner"].get("physics_mode", "baseline") != "baseline":
                p.error("Conditioned WM diagnostics require --dr-profile deploy")
            task, test = collect(args.test_seed, args.lanes, args.device)
            model = Learner(task, args.device, hidden=ck["hidden"]).wm
            model.load_state_dict(ck["learner"]["wm"])
            scores = measure(model, task, test)
        print("checkpoint", json.dumps(scores, allow_nan=False))
        return
    task, data = collect(2107, args.lanes, args.device)
    holdout, test = collect(args.test_seed, args.lanes, args.device)
    torch.manual_seed(2108)
    agent = Learner(task, args.device, hidden=args.hidden)
    before = measure(agent.wm, holdout, test)
    print("before", json.dumps(before, allow_nan=False), flush=True)
    for i in range(args.updates):
        record = agent._update_world_model(data)
        if not all(math.isfinite(float(x)) for x in record.values()):
            raise RuntimeError(f"Non-finite update {i + 1}")
    after = measure(agent.wm, holdout, test)
    print("after", json.dumps(after, allow_nan=False))


if __name__ == "__main__":
    main()
