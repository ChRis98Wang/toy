"""Conditioned WM diagnostics share the training command path without exposing DR to the actor."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(not (Path(__file__).parents[1] / "assets/t1.xml").is_file(),
                    reason="requires locally supplied T1 model")
def test_play_without_deploy_and_with_delayed_physics():
    from t1.learner import Learner
    from t1.physics_context import PHYSICS_DIM
    from t1.world_reference import WIDTH
    from tools.probes import PlayTask, predict

    task = PlayTask("cpu", seed=101, toys=0, gait="cat-smooth")
    agent = Learner(task, "cpu", hidden=32, physics_mode="timed")
    p = torch.tensor([[0., 0., .4]])
    state = p, torch.eye(3)[None], p*0, p*0, task.home[None], task.home[None]*0
    env = SimpleNamespace(task=task, feedback=None, prev=torch.zeros(1, 12), phase=torch.zeros(1),
                          remaining=torch.tensor([18.]), route=None, held=torch.zeros(1, 4, WIDTH))
    action, frame = predict(env, agent, state)
    assert frame.predicted is None and frame.predicted_state is None

    ctx = torch.zeros(1, PHYSICS_DIM)
    ctx[:, :12], ctx[:, 12:24], ctx[:, 36:48], ctx[:, 48:60] = 80., 4., -50., 50.
    env.dynamics = SimpleNamespace(wheel_params=lambda: torch.tensor([[1., 1., .8, .001]]),
                                   physics_context=lambda: ctx)
    env.feedback = SimpleNamespace(observe=lambda s: s, cmd_ticks=torch.tensor([5]),
                                   previous_target=task.gait.reference(env.phase))
    used = []
    hook = agent.wm.drive.register_forward_hook(lambda _m, _args, output: used.append(output))
    try:
        actual, frame = predict(env, agent, state)
    finally:
        hook.remove()
    torch.testing.assert_close(actual, action)
    assert len(used) == 1 and used[0][1][0, -1] == 1.
    assert frame.predicted.shape == (13, 3) and frame.wheel_force.shape == (2, 5, 3)
