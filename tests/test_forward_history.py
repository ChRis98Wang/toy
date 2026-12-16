"""The forward window belongs to the reward and follows each sampled episode."""

import torch

from t1.forward_history import advance_history, empty_history
from t1.sim import DT


def test_forward_window_is_signed_and_has_exact_gradient_support():
    steps = torch.arange(-16., 16.)[:, None] * .0001
    steps.requires_grad_(True)
    history = empty_history(steps[0])
    for t, dx in enumerate(steps):
        speed, history = advance_history(history, dx)
        torch.testing.assert_close(speed, steps[max(0, t - 14):t + 1].mean(0) / DT)
    grad, = torch.autograd.grad(speed.sum(), steps)
    expected = torch.zeros_like(grad)
    expected[-15:] = 1. / .30
    torch.testing.assert_close(grad, expected)


def test_real_forward_history_survives_rollout_and_partial_reset(monkeypatch):
    from mjlab.envs import ManagerBasedRlEnv

    from qyro_t1.registry import env_cfg

    cfg = env_cfg(play=True, seed=7, toys=16, continue_on_contact=True, limit_n=.5)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        legs = env.action_manager.get_term("legs")
        assert legs.task.forward_start
        score = legs.task.reward
        speeds, rows = [], []

        def capture(*args, **kwargs):
            speeds.append(kwargs["net_vx"])
            return score(*args, **kwargs)

        monkeypatch.setattr(legs.task, "reward", capture)
        legs.qvel[:, 0] = torch.tensor([.1, -.1])
        env.sim.forward()
        for t in range(3):
            if t == 1:
                legs.qpos[1, 1] = .5  # one lane exits and resets
                env.sim.forward()
            env.step(torch.zeros(2, 12))
            rows.append(legs.transition)
        dx = torch.stack([r["next_s"][0][:, 0] - r["s"][0][:, 0] for r in rows])
        assert rows[1]["done"].tolist() == [False, True]
        torch.testing.assert_close(speeds[0], dx[0] / DT)
        torch.testing.assert_close(speeds[1], dx[:2].mean(0) / DT)
        torch.testing.assert_close(speeds[2], torch.stack((dx[:, 0].mean(), dx[2, 1])) / DT)
        # Neither the reset nor the next tick may alter the archived history.
        torch.testing.assert_close(rows[1]["forward_history"][:, -2], dx[0])
        assert rows[2]["forward_history"][:, -1].tolist() == [2., 0.]
    finally:
        env.close()


def test_imagination_branches_from_the_pre_action_history(monkeypatch):
    from t1.learner import Learner
    from t1.task import Task

    task = Task("cpu", toys=0)
    task.forward_start = True
    agent = Learner(task, "cpu", hidden=16)
    agent.policy_batch = 2
    p = torch.tensor([[[0., 0., .38]], [[0., 0., .38]]])
    q = task.home.expand(2, 1, -1)
    state = (p, torch.eye(3).expand(2, 1, 3, 3), p * 0, p * 0, q, q * 0)
    phase = torch.zeros(2, 1)
    batch = dict(s=state, phase=phase, done=phase.bool(), contact=torch.ones(2, 1, 4),
                 prev_action=torch.zeros(2, 1, 12))
    previous = torch.tensor([.003, -.002])
    _, h = advance_history(empty_history(previous), previous)
    batch["forward_history"] = h[:, None]
    speeds, increments = [], []

    def capture(before, after, *args, **kwargs):
        speeds.append(kwargs["net_vx"])
        increments.append(after[0][:, 0] - before[0][:, 0])
        flags = torch.zeros_like(speeds[-1], dtype=torch.bool)
        return speeds[-1], flags, flags, {}

    monkeypatch.setattr(task, "reward", capture)
    monkeypatch.setattr(torch, "randperm", lambda n, **kw: torch.tensor([1, 0]))
    agent._imagine(batch)
    assert len(speeds) == 32
    all_dx = torch.stack([previous.flip(0)] + increments)
    for t, speed in enumerate(speeds):
        torch.testing.assert_close(speed, all_dx[max(0, t - 13):t + 2].mean(0) / DT)

    # A bare diagnostic batch without the collector's extra key starts empty.
    del batch["forward_history"]
    speeds.clear()
    increments.clear()
    with torch.no_grad():
        agent._imagine(batch)
    torch.testing.assert_close(speeds[0], increments[0] / DT)
