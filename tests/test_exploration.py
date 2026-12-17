"""Real rollout exploration is independent across episodes and absent at inference."""

import math

import pytest
import torch

from t1.exploration import EXPLORATION_RHO, EXPLORATION_STD, advance_exploration
from t1.learner import Learner
from t1.task import Task


def test_noise_is_stationary_and_resets_only_finished_lanes(monkeypatch):
    assert EXPLORATION_STD == .05 and EXPLORATION_RHO == .85
    previous = torch.linspace(-.1, .1, 36).view(3, 12)
    draw = torch.linspace(1., -1., 36).view(3, 12)
    monkeypatch.setattr(torch, "randn_like", lambda x: draw)
    actual = advance_exploration(previous, torch.tensor([True, False, True]))
    torch.testing.assert_close(actual[[0, 2]], .05 * draw[[0, 2]])
    torch.testing.assert_close(actual[1], .85 * previous[1] + math.sqrt(1 - .85**2) * .05 * draw[1])


def test_real_exploration_precedes_clipping_and_never_persists_in_actor(monkeypatch):
    task = Task(toys=0)
    agent = Learner(task, "cpu", hidden=16)
    p = torch.tensor([[0., 0., .38]])
    q = task.home[None]
    state = p, torch.eye(3)[None], p * 0, p * 0, q, q * 0
    prev, phase = torch.zeros(1, 12), torch.tensor([.25])
    raw = task.action_high[None] + .02
    monkeypatch.setattr(agent.policy, "forward", lambda obs, scan: raw)
    noise = torch.full_like(raw, -.05)
    sample = agent.act(state, prev, phase, noise=noise)
    torch.testing.assert_close(sample, raw + noise)
    torch.testing.assert_close(agent.act(state, prev, phase), task.action_high[None])
    with pytest.raises(ValueError):
        agent.act(state, prev, phase, noise=noise, noise_std=.05)


def test_fixed_course_noise_crosses_rollout_boundary_and_resets_at_timeout(monkeypatch, tmp_path):
    import json

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    from qyro_t1.registry import env_cfg
    from qyro_t1.runner import TgiRunner
    from t1 import exploration

    cfg = env_cfg(seed=2000, toys=16, limit_n=.5, continue_on_contact=True)
    cfg.scene.num_envs = 2
    cfg.actions["legs"].mixed_start = False
    cfg.episode_length_s = .06  # Episode ends one tick into the second rollout.
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"), clip_actions=None)
    try:
        # Exercise the policy-stage AR(1) sampler without a preceding model rollout.
        runner = TgiRunner(env, dict(num_steps_per_env=2, save_interval=10,
                                     warmup=dict(wm_only_iters=0, fpm_bootstrap=0)), tmp_path)
        seen = []

        def capture(noise, done):
            following = advance_exploration(noise, done)
            seen.append((noise, done.clone(), following))
            return following

        monkeypatch.setattr(exploration, "advance_exploration", capture)
        monkeypatch.setattr(runner.agent, "update", lambda batch, **kwargs: {})
        runner.learn(2)
        assert [done.all().item() for _, done, _ in seen] == [False, False, True, False]
        for previous, current in zip(seen, seen[1:]):
            torch.testing.assert_close(previous[2], current[0])
        metrics = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
        assert len(metrics) == 2
        for row in metrics:
            assert row["forward_start"] and row["exploration_rho"] == .85 and row["exploration_std"] == .05
    finally:
        env.close()
