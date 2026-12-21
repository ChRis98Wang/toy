"""PD/DR ablations, replay, inference boundaries and delayed gradients."""
from pathlib import Path

import pytest
import torch

from t1.actor_graph import _copy, _clone, _inputs
from t1.physics_context import PHYSICS_DIM
from t1.physics_wm import Drive, MODES
from t1.warmup import ModelReplay


def context(n=2):
    x = torch.zeros(n, PHYSICS_DIM)
    x[:, :12], x[:, 12:24] = 80., 4.
    x[:, 36:48], x[:, 48:60] = -50., 50.
    return x


def test_same_average_different_switch_time_and_frozen_gradient():
    # Both schedules have a 0.06 rad mean target and the same initial pose.
    drive = Drive("timed").requires_grad_(False)
    dr = context()
    state = (None,) * 4 + (torch.zeros(2, 14), torch.zeros(2, 14))
    previous = torch.tensor([[0.], [.1]]).expand(2, 12).requires_grad_()
    action = torch.tensor([[.1], [0.]]).expand(2, 12).requires_grad_()
    delay = torch.tensor([[.4], [.6]])
    tau, inputs = drive(state, action, previous, delay, dr, drive.encode(dr))
    torch.testing.assert_close(tau[0], tau[1])
    assert not torch.equal(inputs[0, 32:-1], inputs[1, 32:-1])
    now, old = torch.autograd.grad(tau.sum(), (action, previous))
    torch.testing.assert_close(now, ((1 - delay) * 80).expand_as(action))
    torch.testing.assert_close(old, (delay * 80).expand_as(previous))
    assert not any(p.grad is not None for p in drive.parameters())


def test_context_trainable_and_refreshes_in_graph_staging_and_replay():
    x = context()
    x[1, 60] = 1.
    drive = Drive("conditioned")
    z = drive.encode(x)
    assert z.shape == (2, 32) and not torch.equal(z[0], z[1])
    z.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in drive.parameters())
    replay = ModelReplay()
    batch = dict(dr_physics=x[None], dr_delay=torch.zeros(1, 2, 1), forces=torch.randn(1, 2, 13, 3))
    static = _clone(_inputs(batch))
    replay.append(batch)
    update = dict(batch, dr_physics=x.flip(0)[None])
    _copy(static, _inputs(update))
    saved = replay.append(update)
    torch.testing.assert_close(static["dr_physics"][0], saved["dr_physics"][-1])
    torch.testing.assert_close(saved["dr_physics"][0], x)
    assert "forces" not in static


@pytest.mark.skipif(not (Path(__file__).parents[1] / "assets/t1.xml").is_file(),
                    reason="requires locally supplied T1 model")
def test_checkpoint_modes_unchanged_actor_and_two_step_delayed_gradient():
    from t1.learner import Learner
    from t1.task import Task
    task = Task("cpu", seed=101, toys=0, gait="cat-smooth", dr_profile="deploy")
    checkpoint = None
    for mode in MODES:
        torch.manual_seed(123)
        agent = Learner(task, "cpu", hidden=32, physics_mode=mode)
        if checkpoint is None:
            checkpoint = agent.state_dict()
        for key in ("policy", "fpm", "critic"):
            torch.testing.assert_close(agent.models[key].state_dict(), checkpoint[key], atol=0, rtol=0)
        # The normal output head starts at exactly zero.
        with torch.no_grad():
            agent.wm.net[-1].weight.normal_(std=1.e-3)
        ck = agent.state_dict()
        restored = Learner(task, "cpu", hidden=32)
        restored.load_state_dict(ck)
        assert restored.physics_mode == mode
        torch.testing.assert_close(restored.wm.state_dict(), ck["wm"])
        if mode != "baseline":
            with pytest.raises(ValueError, match="Incompatible physics"):
                restored.load_state_dict(dict(ck, physics_version=900))
            with pytest.raises(ValueError, match="deploy"):
                restored._physics_latent({})
    agent.wm.requires_grad_(False)
    p = torch.tensor([[0., 0., .4]])
    s = (p, torch.eye(3)[None], p*0, p*0, task.home[None], task.home[None]*0)
    phase = torch.zeros(1)
    previous = torch.zeros(1, 12)
    action = previous.clone().requires_grad_()
    delay = torch.ones(1, 1)
    target = task.targets(phase, previous)
    dr = dict(dr_delay=delay, dr_prev_target=target, dr_physics=context(1),
              wheel_params=torch.tensor([[1., 1., .8, .001]]))
    first = agent.predict_transition(s, action, previous, phase, dr, target)
    g, = torch.autograd.grad(first[5].sum(), action, retain_graph=True)
    assert torch.count_nonzero(g) == 0
    phase = task.advance(phase)
    # Hold the previous-action feature fixed to isolate the PD delay line.
    second = agent.predict_transition(first, previous, previous, phase, dr, task.targets(phase, action))
    g, = torch.autograd.grad(second[5].sum(), action)
    assert torch.isfinite(g).all() and g.abs().sum() > 0
