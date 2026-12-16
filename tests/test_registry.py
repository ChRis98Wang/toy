"""Exercise the mjlab plugin and compare it against the original T4 collector."""

from dataclasses import asdict

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls

from qyro_t1 import TASK_ID, registry
from t1.sim import Simulator
from t1.train import load


def test_registered_physics_and_reset():
    assert TASK_ID in list_tasks()
    cfg = load_env_cfg(TASK_ID, play=True)
    assert cfg.scene.num_envs == 1
    cfg.scene.num_envs = 2
    cfg.episode_length_s = 0.12
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (2, 394)
        assert obs["critic"].shape == (2, 451)
        legs = env.action_manager.get_term("legs")
        direct = Simulator(legs.task, 2, "cpu", episode_steps=6)
        direct.phase.copy_(legs.phase)
        direct.ctrl[:] = direct.task.gait.reference(direct.phase)
        for i in range(6):
            actions = torch.linspace(-0.10, 0.10, 24).view(2, 12)
            row, _ = direct.step(actions)
            obs, reward, terminated, timeout, _ = env.step(actions)
            assert timeout.all().item() == (i == 5)
            assert torch.equal(terminated | timeout, row["done"])
            torch.testing.assert_close(reward, row["reward"], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(
                legs.transition["forces"], row["forces"], atol=1e-4, rtol=1e-4
            )
            for a, b in zip(legs.transition["next_s"], row["next_s"]):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        assert not legs.prev.any()
        assert torch.equal(legs.transition["action"], actions)
    finally:
        env.close()


def test_tgi_runner(tmp_path):
    cfg = load_env_cfg(TASK_ID)
    assert cfg.scene.num_envs == 64
    cfg.scene.num_envs = 3
    opts = asdict(load_rl_cfg(TASK_ID))
    opts["num_steps_per_env"] = 8
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"), clip_actions=1.0)
    try:
        runner = load_runner_cls(TASK_ID)(env, opts, tmp_path, device="cpu")
        obs, _ = env.reset()
        act = runner.get_inference_policy()(obs)
        legs = runner.legs
        torch.testing.assert_close(act, legs.agent.act(legs.state(), legs.prev, legs.phase))
        # The default batch is exercised separately by the short CPU pilot.
        assert runner.agent.policy_batch == 2048
        runner.agent.policy_batch = 16
        runner.learn(num_learning_iterations=1)
        path = tmp_path / "latest.pt"
        ck = load(path)
        assert ck["task"] == registry.TASK
        assert ck["iteration"] == 1
        assert set(ck["learner"]["optimizers"]) == {"policy", "critic", "wm", "fpm"}
        runner.load(path)
        assert runner.iteration == 1
    finally:
        env.close()
