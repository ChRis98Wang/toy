"""The timed collector skips only the two discarded observation networks."""

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

from qyro_t1.registry import env_cfg


def test_observations_are_minimal_only_for_explicit_collection():
    for play in (False, True):
        assert set(env_cfg(play=play).observations) == {"actor", "critic"}
    assert set(env_cfg(collect_only=True).observations) == {"collector"}
    with pytest.raises(ValueError, match="collect_only"):
        env_cfg(play=True, collect_only=True)


def _rollout(collect_only):
    cfg = env_cfg(
        collect_only=collect_only, dr_profile="deploy", waypoint_mode="fan",
        limit_n=.5, seed=2000, toys=16,
    )
    cfg.scene.num_envs = 2
    cfg.seed = 2000
    cfg.actions["legs"].mixed_start = False
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        legs = env.action_manager.get_term("legs")
        legs.agent.configure_toy_risk("expected")
        calls = {"actor_obs": 0, "critic_obs": 0}

        def count(name, original):
            def wrapped():
                calls[name] += 1
                return original()
            return wrapped

        for method in calls:
            setattr(legs, method, count(method, getattr(legs, method)))
        obs, _ = env.reset()
        if collect_only:
            assert obs["collector"].shape == (2, 1)
        # First lane terminates in the middle of a rollout. Keep the other
        # lane's delayed feedback, cached noise sample and action history.
        legs.feedback.obs_ticks[:] = 1
        legs.feedback.cmd_ticks[:] = torch.tensor([2, 5])
        rows = []
        for t in range(4):
            legs.agent.fpm_active = t >= 2
            state = legs.policy_state()
            action = legs.agent.act(
                state, legs.prev, legs.phase, legs.held,
                route=legs.route, remaining=legs.remaining, noise_std=.05,
            )
            if t == 1:
                env.episode_length_buf[0] = env.max_episode_length - 1
            _, reward, terminated, timeout, _ = env.step(action)
            if t == 1:
                assert timeout.tolist() == [True, False]
            # Snapshot before mjlab reuses its buffers on the next step.
            rows.append((
                state, action, reward.clone(), terminated.clone(), timeout.clone(),
                legs.feedback.age.clone(), legs.transition, legs.info,
            ))
        expected = 0 if collect_only else 5
        assert calls == {"actor_obs": expected, "critic_obs": expected}
        return rows
    finally:
        env.close()


def test_collect_only_preserves_policy_feedback_rewards_and_transitions():
    with torch.random.fork_rng(devices=[]):
        baseline = _rollout(False)
        fast = _rollout(True)
    torch.testing.assert_close(fast, baseline, rtol=0, atol=0, equal_nan=True)
