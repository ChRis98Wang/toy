"""CPU-only, read-only Trot and Cat gait and gradient checks.

Run from the branch containing the checkpoint's gait and assets/t1.xml:
  .venv/bin/python -m tools.gait_bptt runs/.../latest.pt --output gait-check.json

No training, checkpoint edits, viewer or reference actions. The actor probes
run the real Learner._imagine graph with its event cuts, before grad clipping.
Use the saved waypoint mode and nominal physics (DR off), including for deploy
checkpoints. Only the separate exploration lanes receive action noise.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from t1.eth.rotations import yaw_mat
from t1.exploration import EXPLORATION_STD, EXPLORATION_RHO, advance_exploration
from t1.forward_history import advance_history, empty_history
from t1.gait_cost import TrainingSchedule
from t1.learner import Learner
from t1.sim import DT, SUBSTEPS, Simulator, replay_waypoint_mode
from t1.task import ACTION_CONTRACT, TROT_CLEARANCE, Task
from t1.train import source_hash, stack


def number(x):
    x = float(x.detach()) if torch.is_tensor(x) else float(x)
    return x if math.isfinite(x) else None


def ratio(a, b):
    return number(a / b) if abs(float(b)) > 1e-12 else None


@torch.no_grad()
def collect(task, agent, steps, *, fan_seed=None):
    """First episode from two phases, with paired policy, exploration and home runs."""
    if (task.waypoint_mode == "fan") != (fan_seed is not None):
        raise ValueError("Provide a paired waypoint seed exactly for fan checkpoints")
    sim = Simulator(task, 6, "cpu", mixed_start=False, replay_profile="off", replay_fan_seed=fan_seed)
    sim.phase.copy_(torch.tensor([0., .5] * 3))
    history = empty_history(sim.phase)
    noise = torch.zeros_like(sim.prev)
    noise[2:4] = EXPLORATION_STD * torch.randn_like(noise[2:4])
    rows, notes = [], []
    for _ in range(steps):
        action = agent.act(sim.state(), sim.prev, sim.phase, remaining=sim.remaining, route=sim.route, noise=noise)
        action[4:].zero_()
        row, info = sim.step(action)
        if task.forward_start:
            # The standalone simulator does not own the manager's reward buffer.
            # Give each imagined start exactly its preceding physical displacements.
            row["forward_history"] = history
            dx = row["next_s"][0][..., 0] - row["s"][0][..., 0]
            row["net_vx"], history = advance_history(history, dx)
            history[row["done"]] = 0.
            noise[2:4] = advance_exploration(noise[2:4], row["done"][2:4])
        else:
            noise[2:4] = EXPLORATION_STD * torch.randn_like(noise[2:4])
        rows.append(row)
        notes.append(info)
    b, info = stack(rows), stack(notes)
    live = torch.cat([torch.ones_like(b["done"][:1]), (~b["done"][:-1]).cumprod(0).bool()])
    stance, wave, _ = task.gait.clock(task.advance(b["phase"]))
    z = task.feet(b["next_s"])[..., 2]
    c = b["next_contact"].float()
    dx = b["next_s"][0][..., 0] - b["s"][0][..., 0]
    report = {}
    for start, mode in [(0, "policy"), (2, "policy_with_noise"), (4, "zero_action")]:
        valid = live.clone()
        valid[:, :start] = False
        valid[:, start + 2:] = False
        high = (wave * task.gait.lift > .06) & valid[..., None]
        swing = ~stance & valid[..., None]
        support = stance & valid[..., None]
        report[mode] = dict(
            steps_per_lane=valid[:, start:start + 2].sum(0).tolist(),
            net_x_m_per_lane=(dx * valid).sum(0)[start:start + 2].tolist(),
            forward_mps=number(dx[valid].mean() / DT),
            gait_agreement=number(info["sync"][valid].mean()),
            loaded_during_stance=number(c[support].mean()),
            loaded_during_swing=number(c[swing].mean()),
            unloaded_when_target_above_60mm=number((1 - c[high]).mean()),
            foot_z_mm_p95_when_target_above_60mm=number(torch.quantile(z[high] * 1000, .95)) if high.any() else None,
            fraction_all_feet_z_below_zero=number((z[valid] < 0).all(-1).float().mean()),
            toy_hit_steps=int(info["toy_hit"][valid].sum()),
            action_rms=number(b["action"][valid].square().mean().sqrt()),
            slip_mps=number(info["stance_slip_mps"][valid].mean()),
            landing_cost=number(info["landing_cost"][valid].mean()),
            wm_vs_task_contact_label_disagreement=number(
                ((b["forces"][..., :4, :].norm(dim=-1) > 1.) != (c > .5))[valid].float().mean()),
        )
        if "route" in b:
            switches = b["route"][..., 5] != b["next_route"][..., 5]
            report[mode].update(
                first_waypoint_xy_yaw=b["route"][0, start, :3].tolist(),
                waypoint_switches_per_lane=(switches & valid).sum(0)[start:start + 2].tolist(),
                route_progress_mps=number(info["route_progress_mps"][valid].mean()),
            )
        if task.forward_start:
            report[mode]["stall_rate"] = number((b["net_vx"][valid] < .02).float().mean())

    # Only the first two lanes initialize imagination. Do not train on these rows.
    def take(x):
        return x[:, :2][live[:, :2]].unsqueeze(1)

    keys = ["s", "prev_action", "phase", "contact", "remaining", "held", "done"]
    if "route" in b:
        # _imagine advances this seed from predicted poses, never from future labels.
        keys.append("route")
    if task.forward_start:
        keys.append("forward_history")
    batch = {k: tuple(take(t) for t in b[k]) if k == "s" else take(b[k]) for k in keys}
    return report, batch


def legacy_terms(task, s, s1, phase, c, info):
    """Split the earlier clearance clock by the product rule at the same state."""
    next_phase = task.advance(phase)
    expected, _ = task.gait.contact_clock(next_phase)
    dx = s1[0][..., 0] - s[0][..., 0]
    if "route_progress_mps" in info:
        dx = .8 * info["route_progress_mps"] * DT + .2 * dx
    pace = (dx / (task.gait.speed * DT)).clamp(-1., 1.)
    factor = (1. + pace) * .5
    agreement = 1.2 * (expected * c + (1. - expected) * (1. - c)).mean(-1)
    agreement = agreement.masked_fill(info["fall"] | info["outside"], 0.)
    torch.testing.assert_close(agreement * factor, info["clock_reward"])
    fp = task.feet(s1)
    rot = yaw_mat(s1[1])[..., :2, :2].transpose(-1, -2)
    footprint = fp[..., None, :2] + task.footprint @ rot.unsqueeze(-3)
    maxh = task.hm.query(footprint).amax(-1)
    wave = task.gait.clock(next_phase)[1]
    h = wave * (task.gait.lift + .55 * maxh)
    h = (h + .020 * ((wave + 1e-12).sqrt() - 1e-6) * (1. - info["support"])).clamp_max(.13)
    return dict(
        clock_via_load=factor.detach() * agreement,
        clock_via_pace=factor * agreement.detach(),
        height=-7. * (fp[..., 2] - h).abs().mean(-1),
    )


def gradient_probe(task, agent, batch, count):
    agent.policy_batch = count
    for network in (agent.wm, agent.critic, agent.fpm):
        network.requires_grad_(False)
    originals, components, actions, values = [], [], [], []
    reward = task.reward

    def measure(s, s1, a, prev, phase, contact, c, **kwargs):
        r, done, event, info = reward(s, s1, a, prev, phase, contact, c, **kwargs)
        originals.append(r)
        actions.append(a)
        if task.forward_start:
            terms = dict(
                clock_via_load=info["clock_reward"],
                stall=info["stall_reward"],
                swing_forward=info["swing_forward_reward"],
                push=info["push_reward"],
                height=info["height_reward"],
                spread=-task.schedule.gait * info["spread_cost"], phase_match=-task.schedule.gait * info["phase_cost"],
                **({"approach": -task.schedule.approach * info["approach_cost"]} if task.toy_field is not None else {}),
            )
        else:
            terms = legacy_terms(task, s, s1, phase, c, info)
        terms.update(
            progress=info["progress_reward"], touchdown=info["touchdown_reward"],
            placement=-.55 * task.schedule.target * info["landing_cost"], slip=-.8 * info["stance_slip_mps"],
        )
        if not task.forward_start:
            terms["clock_total"] = info["clock_reward"]
        components.append(terms)
        return r, done, event, info

    task.reward = measure
    hook = agent.critic.register_forward_hook(lambda m, args, out: values.append(out))
    try:
        loss, _, _, _, _ = agent._imagine(batch)
    finally:
        hook.remove()
        task.reward = reward
    ret = -loss
    # Each weight includes the discount, mean over samples, early events and terminal cuts.
    weights = torch.autograd.grad(ret, originals + [values[0]], retain_graph=True)
    w, v_w = torch.stack(weights[:-1]).detach(), weights[-1].detach()
    effective = (w != 0).sum(0)
    params = tuple(agent.policy.parameters())
    terms = {"total_including_critic": ret}
    terms.update({k: (torch.stack([d[k] for d in components]) * w).sum() for k in components[0]})
    terms["critic_bootstrap"] = (values[0] * v_w).sum()
    grads = {}
    for name, component in terms.items():
        g = torch.autograd.grad(component, (actions[0], *params), retain_graph=True)
        grads[name] = (g[0].flatten().detach(), torch.cat([p.flatten() for p in g[1:]]).detach())
    if task.forward_start:
        grads["clock_total"] = grads["clock_via_load"]
    else:
        torch.testing.assert_close(
            grads["clock_total"][1], grads["clock_via_load"][1] + grads["clock_via_pace"][1],
            atol=1e-4, rtol=1e-3,
        )

    def stats(g, full):
        return dict(l2=number(g.norm()), norm_over_total=ratio(g.norm(), full.norm()),
                    cos_to_total=ratio(g @ full, g.norm() * full.norm()))

    full = grads["total_including_critic"]
    report = {k: dict(first_action=stats(g[0], full[0]), actor=stats(g[1], full[1])) for k, g in grads.items()}
    return dict(n=count, horizon=agent.horizon, mean_reward_steps=number(effective.float().mean()),
                full_horizon_fraction=number((effective == agent.horizon).float().mean()),
                return_mean=number(ret), gradients=report)


def impulse_response(task, agent, settle=200, eps=.01):
    """Compare a home-pose impulse response against a WM. No policy/reward or resets.

    Uses the checkpoint's Task on CPU with nominal T1 dynamics (wheel kd=0.5).
    State sensitivities are for one open-loop, normalized action pulse. A centered
    finite difference at a contact switch is a secant and can depend on eps.
    """
    if task.action_home.device.type != "cpu" or next(agent.wm.parameters()).device.type != "cpu":
        raise ValueError("Physics probe needs the Task and WM on CPU")
    if agent.task is not task or agent.horizon != 32 or task.action_home.numel() != 12:
        raise ValueError("Expected the same direct-joint T1 task, 12 controls and 32-step WM")
    if not isinstance(settle, int) or settle < 0 or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Need nonnegative integer settle and positive finite eps")
    if torch.is_inference_mode_enabled():
        raise ValueError("Run the WM Jacobian probe outside torch.inference_mode()")

    def measure(state):
        return torch.stack((state[0][:, 0], task.feet(state)[:, 0, 2], state[2][:, 0]), -1)

    def fd(y):
        return (y[1:13] - y[13:25]) / (2 * eps)

    def similarity(a, b):
        # A vanished gradient has no direction.
        if min(float(a.norm()), float(b.norm())) <= 1e-8:
            return None
        return float(torch.nn.functional.cosine_similarity(a, b, dim=0).clamp(-1, 1))

    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        torch.manual_seed(7)
        eye = torch.eye(12, dtype=task.action_home.dtype)
        pulse = torch.cat((eye.new_zeros(1, 12), eps * eye, -eps * eye))
        if not torch.equal(pulse, task.clip_action(pulse)):
            raise ValueError("Pulse would be clipped, reduce eps")
        sim = Simulator(task, len(pulse), "cpu", wheel_kd=.5, mixed_start=False)
        phase = torch.zeros_like(sim.phase)
        zero = torch.zeros_like(pulse)
        for _ in range(settle):
            for _ in range(SUBSTEPS):
                sim.sim.step()
            phase = task.advance(phase)
        state = sim.state()
        if any(not torch.allclose(x, x[:1].expand_as(x), rtol=0., atol=1e-7) for x in state):
            raise RuntimeError("Physics lanes did not settle to a common starting state")
        origin = measure(state)
        report = dict(
            protocol="One 20 ms pulse per action channel, then home. Open loop, phase starts at 0 before settling. No policy, rewards, event cuts, resets or DR. Nominal wheel kd=0.5.",
            gait=task.gait.name, control_dt_s=DT, settle_steps=settle, eps=eps,
            start_phase=float(phase[0]), start_vx_mps=float(state[2][0, 0]),
            start_foot_z_mm=(task.feet(state)[0, :, 2] * 1000.).tolist(), horizons={},
        )
        first = pulse.clone().requires_grad_(True)
        previous = zero
        for h in range(1, 33):
            action = first if h == 1 else zero
            terrain, geo = task.wm_inputs(state)
            state, *_ = agent.wm.step_full(state, terrain, action, previous, phase, geo)
            previous = action
            phase = task.advance(phase)
            with torch.no_grad():
                sim.ctrl[:] = task.targets(phase, action.detach())
                for _ in range(SUBSTEPS):
                    sim.sim.step()
            if h not in (1, 4, 8, 16, 32):
                continue
            physical = measure(sim.state()) - origin
            imagined = measure(state) - origin
            if not torch.isfinite(physical).all() or not torch.isfinite(imagined).all():
                raise FloatingPointError(f"Non-finite physics or WM output at step {h}")
            ref, numerical = fd(physical), fd(imagined.detach())
            metrics = {}
            for i, label in enumerate(("dx_m", "fl_dz_m", "dvx_mps")):
                grad = torch.autograd.grad(imagined[0, i], first, retain_graph=True)[0][0]
                if not torch.isfinite(grad).all():
                    raise FloatingPointError(f"Non-finite WM derivative for {label} at step {h}")
                r = ref[:, i]
                rn, gn = float(r.norm()), float(grad.norm())
                metrics[label] = dict(
                    physical_baseline=float(physical[0, i]), wm_baseline=float(imagined[0, i].detach()),
                    physical_grad_norm=rn, wm_grad_norm=gn,
                    wm_to_physical_norm=gn / rn if rn > 1e-8 else None,
                    cos_wm_physics=similarity(grad, r), cos_wm_fd=similarity(grad, numerical[:, i]),
                )
            report["horizons"][str(h)] = metrics
        return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--output", type=Path, help="New JSON path, never overwritten")
    p.add_argument("--steps", type=int, default=120, help="Real control ticks per lane, default 120")
    p.add_argument("--batch", type=int, default=16, help="Imagined starts, default 16")
    p.add_argument("--seed", type=int, default=53)
    p.add_argument("--skip-physics", action="store_true", help="Skip additional impulse sensitivity comparison")
    args = p.parse_args()
    if not 1 <= args.batch <= 128 or not 1 <= args.steps <= 900:
        p.error("Use 1..128 imagination starts and 1..900 real steps")
    if args.output and args.output.exists():
        p.error("Choose a new output file")
    if not Path("assets/t1.xml").is_file():
        p.error("Run from the toy branch root containing assets/t1.xml")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    rec = ck.get("record", {})
    training_dr = (ck.get("domain") or {}).get("profile", rec.get("dr_profile", "off"))
    if (ck.get("format") != "qyro_t1_tgi_v1" or ck["learner"].get("action_contract") != ACTION_CONTRACT
            or not ck.get("continue_on_contact") or rec.get("reward_profile") != TROT_CLEARANCE
            or not ck["task"].get("precision") or ck.get("wheel_kd") != .5 or training_dr not in ("off", "dynamics", "deploy")):
        p.error("Expected direct_joint_v1 contact-course checkpoint trained with DR off, dynamics or deploy")
    if ck["task"].get("gait", "trot") != Task(toys=0).gait.name:
        p.error("Run in the worktree for the saved gait")
    # These three training profiles have the same toy geometry. This probe
    # deliberately runs without randomized physics, IMU noise or delay buffers.
    mode = replay_waypoint_mode(ck)
    config = dict(ck["task"], waypoint_mode=mode, dr_profile="off")
    task = Task("cpu", **config)
    fan_seed = config["seed"] if mode == "fan" else None
    task.forward_start = rec.get("forward_start", False)
    task.contact_cost_scale = rec["contact_cost_scale"]
    if "wheel_cost_scale" in rec:
        task.schedule = TrainingSchedule.for_update(max(1, rec.get("policy_iteration", ck["iteration"])))
    agent = Learner(task, "cpu", hidden=ck["hidden"])
    agent.load_state_dict(ck["learner"])
    keys = (
        "forward_mps", "gait_agreement", "policy_grad", "contact_accuracy", "fpm_label_share", "wm_dyn",
        "block_goal_rate", "episode_mean_dx_m", "contact_cost_scale", "net_forward_mps", "stall_rate",
        "reverse_rate", "swing_unloaded_rate", "stance_loaded_rate",
        "wheel_torque_mae_nm", "wheel_speed_mae_rad_s", "wheel_hit_brier", "imagined_wheel_cut_share",
    )
    report = dict(
        iteration=ck["iteration"], gait=task.gait.name, seed=args.seed, task=config,
        training_dr_profile=training_dr, diagnostic_dr_profile="off",
        waypoint_mode=mode, field_width_m=2 * task.half_width, fan_seed=fan_seed,
        forward_start=task.forward_start, source_and_model_match=ck.get("source") == source_hash(),
        exploration_rho=EXPLORATION_RHO if task.forward_start else 0., exploration_std=EXPLORATION_STD,
        training={k: rec[k] for k in keys if k in rec},
    )
    report["simulation"], batch = collect(task, agent, args.steps, fan_seed=fan_seed)
    report["bptt"] = gradient_probe(task, agent, batch, args.batch)
    if not args.skip_physics:
        report["home_impulse"] = impulse_response(task, agent)
    clock = ("新时钟只经过接触概率，clock_total 与 clock_via_load 相同。" if task.forward_start
             else "旧时钟按乘积法则分成接触概率路径和前进速度因子路径。")
    report["reading_guide"] = {
        "domain": f"存档训练随机域为 {training_dr}。本次仿真、想象与脉冲诊断均使用 off，不模拟随机动力学、感知噪声或指令和反馈延迟。",
        "simulation": "起点第一回合，两种初相位。policy 为学习策略，policy_with_noise 按该版探索参数加噪声，zero_action 固定 home。"
                      "foot_z 是世界系高度，仅在平地起步时可当作离地高度。",
        "bptt": "用无噪声策略的仿真状态初始化 32 步想象。mean_reward_steps 统计事件或终止前参与回传的奖励步数（含事件步）。",
        "gradients": "actor 为全部 Actor 参数的梯度，first_action 为首步归一化动作梯度。均取回报上升方向。"
                     "norm_over_total 是裁剪前各项梯度范数与总回报梯度范数之比，不能相加。" + clock,
        "home_impulse": "在 home 稳定后，首步逐关节施加正负 0.01 脉冲，之后为零。dx_m 对应前进位移，fl_dz_m 对应左前足高度。"
                        "cos_wm_physics 比较世界模型梯度和仿真中心差分，cos_wm_fd 只检验模型内部求导。"
                        "接触切换处的差分受扰动幅度影响，仅代表这个状态。",
    }
    data = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(data + "\n")
    print(data)


if __name__ == "__main__":
    main()
