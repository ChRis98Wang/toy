"""Training and differentiable contact mechanics under per-episode deploy DR."""

import torch

from t1 import wheel_dynamics as wd
from t1.learner import Learner
from t1.task import Task
from t1.warmup import ModelReplay
from t1.waypoints import advance


def _state(task, n):
    p = torch.tensor([[0., 0., .40]]).expand(n, 3)
    qd = torch.zeros(n, 14)
    qd[:, (9, 13)] = torch.tensor([4., -4.])
    return p, torch.eye(3).expand(n, 3, 3), p * 0, p * 0, task.home.expand(n, 14), qd


def test_rolling_resistance_and_friction_follow_the_sampled_lane():
    task = Task("cpu", toys=0)
    s = _state(task, 2)
    _, geo = task.wm_inputs(s)
    nominal = task.wheel_mu.clone()
    params = torch.tensor([[.8, 1.2, .1, .00035], [1.2, .8, 4., .0021]])
    g = wd.with_episode(geo, params)["wheel"]
    torch.testing.assert_close(g["inertia"], task.axle_inertia * params[:, :2])
    torch.testing.assert_close(g["mu"][:, :, 0], params[:, 2:3].expand(-1, 2))
    torch.testing.assert_close(g["mu"][:, :, 1:], nominal[:, 1:].expand(2, -1, -1))
    torch.testing.assert_close(task.wheel_mu, nominal)
    assert "rolling_arm" not in geo["wheel"]
    # Isolate rolling resistance with finite normal pressure, no traction
    # or passive bearing damping. Integrate contact torque independently.
    g = dict(g, damping=0., mu=torch.zeros_like(g["mu"]), gap=torch.zeros_like(g["gap"]))
    g["gap"][..., 1:] = 1.
    raw = torch.zeros(2, 2, 5, 4, requires_grad=True)
    hit = torch.zeros(2, 2, 4)
    w = wd.solve_wheels(g, raw, hit, .020, 100.)
    force = w["force"][..., 0, 2]
    omega = g["omega"] + g["axle"] * (w["speed"] - g["speed"]).unsqueeze(-1)
    assert (w["rolling_moment"] * omega).sum(-1).max() < 0
    assert (w["rolling_moment"].norm(dim=-1) <= force * params[:, 3:] + 1e-6).all()
    assert (w["speed"].abs() < g["speed"].abs()).all()
    torch.testing.assert_close(w["speed"], g["speed"] + .020 * w["torque"] / g["inertia"])
    w["speed"].square().sum().backward()
    assert torch.isfinite(raw.grad).all() and raw.grad.abs().sum() > 0
    air = wd.solve_wheels(dict(g, gap=torch.ones_like(g["gap"])), raw, hit, .020, 100.)
    assert not air["rolling_moment"].any()


def test_action_latency_in_target_angles_has_a_delayed_gradient():
    task = Task("cpu", toys=0)
    phase = torch.tensor([.1, .4, .7])
    previous = torch.full((3, 12), -.02, requires_grad=True)
    current = torch.full((3, 12), .05, requires_grad=True)
    delay = torch.tensor([[0.], [.6], [1.]])
    prior = task.targets(phase, previous)
    next_phase = task.advance(phase)
    applied = wd.effective_action(task, current, phase, prior, delay)
    expected = torch.lerp(task.targets(next_phase, current), prior, delay)
    torch.testing.assert_close(task.targets(next_phase, applied), expected)
    applied.sum().backward()
    torch.testing.assert_close(current.grad, (1 - delay).expand_as(current))
    torch.testing.assert_close(previous.grad, delay.expand_as(previous))


def test_replay_and_imagination_use_matched_episode_parameters(monkeypatch):
    task = Task("cpu", toys=0)
    agent = Learner(task, "cpu", hidden=16)
    n = 2
    state = _state(task, n)
    old = list(state)
    old[4] = old[4] + .02
    phase = torch.tensor([0., .5])
    action = torch.zeros(n, 12)
    bias = torch.zeros(n, 17)
    bias[:, 3:] = .003
    batch = dict(
        # Both targets are reached immediately. The second imagined
        # target must come from predicted motion, never next_route.
        route=torch.tensor([[.02, .04, .1, 0., 0., 123.], [.06, -.01, -.2, 0., 0., 345.]]),
        next_route=torch.full((2, 6), 1000.),
        s=tuple(x[None].expand(2, *x.shape) for x in state),
        prev_action=action, action=action, phase=phase, contact=torch.ones(n, 4),
        done=torch.zeros(n, dtype=torch.bool), dr_bias=bias, dr_obs_delay=torch.tensor([False, True]),
        dr_intensity=torch.zeros(n), dr_previous=torch.cat([x.flatten(1) for x in old], -1),
        dr_delay=torch.ones(n, 1), dr_prev_target=task.targets(phase, action),
        wheel_params=torch.tensor([[.8, 1.2, .1, .00035], [1.2, .8, 4., .0021]]),
    )
    batch = {k: x if k == "s" else torch.stack((x, x)) for k, x in batch.items()}
    batch["wheel_params"][1, 0, 2] = .7
    replay = ModelReplay().append(batch)
    assert replay.keys() == batch.keys()
    record = []
    observations = []
    physical = []
    step = agent.wm.step_full

    def capture(S, terrain, applied, prev, ph, geo, wheels):
        record.append((geo["floor_mu"], applied, prev, ph))
        physical.append(S)
        return step(S, terrain, applied, prev, ph, geo, wheels)

    monkeypatch.setattr(agent.wm, "step_full", capture)
    hook = agent.policy.register_forward_pre_hook(lambda m, xs: observations.append(xs[0]))
    try:
        loss, features, *_ = agent._imagine(batch, idx=torch.tensor([1, 2]))
    finally:
        hook.remove()
    assert len(record) == 32
    for mu, applied, prior, ph in record:
        torch.testing.assert_close(mu[:, 0], torch.tensor([4., .7]))
        torch.testing.assert_close(task.targets(task.advance(ph), applied), task.targets(ph, prior))
    order = torch.tensor([1, 0])
    measured = list(x[order] for x in state)
    measured[4] = measured[4] + torch.tensor([[.023], [.003]])
    route = batch["route"].flatten(0, 1)[[1, 2]]
    expected = agent.proprio(measured, action, phase[order], torch.full_like(phase, 18.), route=route)
    torch.testing.assert_close(observations[0], expected)
    next_route = advance(route, physical[1])
    assert (next_route[:, 5] != route[:, 5]).all()
    expected_cmd = task.waypoint(physical[1], torch.full_like(phase, 17.98), route=next_route)
    torch.testing.assert_close(features[1, :, 51:56], expected_cmd)
    # Lane 0 observes the preceding pose, with the current command.
    torch.testing.assert_close(observations[1][1, 51:56], expected_cmd[1])
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in agent.policy.parameters())


def test_model_warmup_uses_real_contacts_and_the_measured_scan_origin(monkeypatch):
    task = Task("cpu", toys=0)
    agent = Learner(task, "cpu", hidden=16)
    agent.wm_batch = 8
    t, n = 8, 2
    phase = torch.arange(t * n).reshape(t, n) * .02
    state = tuple(x[None].expand(t, *x.shape) for x in _state(task, n))
    # The robot has already advanced two centimetres since the delayed
    # feedback. Starting FPM predicts zero offset, so the initial error
    # to an actual touchdown under the current foot must be 2 cm.
    previous = torch.cat([x.flatten(2) for x in state], -1)
    previous[..., 0] -= .02
    action = torch.zeros(t, n, 12)
    params = torch.ones(t, n, 4)
    params[..., 2] = .5 + phase
    params[..., 3] = .001
    targets = task.targets(task.advance(phase), action) + task.scale * .05
    batch = dict(
        s=state, next_s=state, action=action, prev_action=action, phase=phase,
        contact=torch.zeros(t, n, 4), next_contact=torch.ones(t, n, 4),
        done=torch.zeros(t, n, dtype=torch.bool), forces=torch.zeros(t, n, 13, 3),
        wheel_forces=torch.zeros(t, n, 2, 4, 3), wheel_toy_forces=torch.zeros(t, n, 2, 4, 3),
        wheel_toy_hit=torch.zeros(t, n, 2, 4, dtype=torch.bool), wheel_torque=torch.zeros(t, n, 2),
        wheel_params=params, dr_delay=torch.full((t, n, 1), .6), dr_prev_target=targets,
        dr_previous=previous, dr_intensity=phase * 0, dr_obs_delay=torch.ones(t, n, dtype=torch.bool),
        dr_bias=torch.zeros(t, n, 17),
    )
    batch["wheel_toy_hit"][3, 0, 1, 2] = True
    step, offsets = agent.wm.step_full, []

    def capture(S, terrain, applied, prev, ph, geo, wheels):
        offsets.append(ph)
        torch.testing.assert_close(geo["floor_mu"][:, 0], .5 + ph)
        torch.testing.assert_close(applied, torch.full_like(applied, .03))
        return step(S, terrain, applied, prev, ph, geo, wheels)

    monkeypatch.setattr(agent.wm, "step_full", capture)
    result = agent.update(batch, model_only=True)
    assert len(offsets) == 8 and result["wm_updates"] == result["fpm_updates"] == 1
    assert abs(result["fpm_xy_error_m"] - .02) < 1e-5
