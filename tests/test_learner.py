"""Boundary conditions for the adapted ETH TGI trainer."""

import torch

from t1.eth.foothold import foothold_labels
from t1.eth.returns import event_return, lambda_returns


def test_touchdown_labels_use_heading_and_never_cross_reset():
    feet = torch.zeros(4, 1, 4, 3)
    next_feet = feet.clone()
    next_feet[1, 0, 0, 1] = 0.06
    next_feet[3, 0, 1, 0] = 0.09
    R = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]).expand(4, 1, 3, 3)
    c = torch.zeros(4, 1, 4)
    c1 = c.clone()
    c1[1, 0, 0] = c1[3, 0, 1] = 1.
    done = torch.tensor([False, True, False, False])[:, None]
    label, valid = foothold_labels(feet, next_feet, R, c, c1, done)
    assert valid.sum().item() == 4
    assert valid[:2, 0, 0].all() and valid[2:, 0, 1].all()
    assert torch.all(label[~valid] == 0.)
    torch.testing.assert_close(label[:2, 0, 0], torch.tensor([[0.06, 0.]]).expand(2, 2))
    torch.testing.assert_close(label[2:, 0, 1], torch.tensor([[0., -0.09]]).expand(2, 2))


def test_event_bootstraps_once_and_terminal_cuts_gradient():
    reward = torch.ones(3, 2, requires_grad=True)
    value = torch.full_like(reward, 10., requires_grad=True)
    done = torch.zeros_like(reward, dtype=torch.bool)
    event = done.clone()
    event[1, :] = True
    done[1, 1] = True
    ret = event_return(reward, done, event, value, gamma=0.5)
    torch.testing.assert_close(ret, torch.tensor([4., 1.5]))
    ret.sum().backward()
    torch.testing.assert_close(reward.grad, torch.tensor([[1., 1.], [0.5, 0.5], [0., 0.]]))
    torch.testing.assert_close(value.grad, torch.tensor([[0., 0.], [0.25, 0.], [0., 0.]]))
    targets = lambda_returns(reward, done, value, gamma=0.5, lam=1.)
    assert not targets.requires_grad
    torch.testing.assert_close(targets, torch.tensor([[3., 1.5], [4., 1.], [6., 6.]]))


def test_fixed_horizon_and_full_return_gradient():
    import pytest
    from t1.learner import Learner

    with pytest.raises(ValueError, match="32"):
        Learner(None, "cpu", horizon=4)
    r = torch.zeros(32, 1, requires_grad=True)
    mask = torch.zeros_like(r, dtype=torch.bool)
    value = torch.zeros_like(r, requires_grad=True)
    event_return(r, mask, mask, value, 0.99).sum().backward()
    torch.testing.assert_close(r.grad[-1], torch.tensor([0.99**31]))
    torch.testing.assert_close(value.grad[-1], torch.tensor([0.99**32]))


def test_blocked_scan_and_legacy_evaluation(monkeypatch):
    from t1.learner import Learner
    from t1.task import Task

    task = Task("cpu", toys=0)
    agent = Learner(task, "cpu", hidden=32)
    pos = torch.tensor([[0., 0., 0.38]])
    rot = torch.eye(3)[None]
    state = (pos, rot, pos * 0, pos * 0, task.home[None], task.home[None] * 0)
    prev, phase = torch.zeros(1, 12), torch.zeros(1)
    obs = task.proprio(state, prev, phase)
    monkeypatch.setattr(task.toy_footprint, "contains", lambda x: torch.ones_like(x[..., 0], dtype=torch.bool))
    scan = agent._scan(state, obs)
    assert scan.shape == (1, 340) and torch.isfinite(scan).all()
    assert not scan[:, -8:].any()
    assert torch.isfinite(agent._critic_features(state, prev, phase, torch.ones(1, 4))).all()
    task = Task("cpu", toys=0, precision=False)
    agent = Learner(task, "cpu", hidden=32)
    agent._build(32, 3e-4, legacy=True)
    old = agent.state_dict()
    clone = Learner(task, "cpu", hidden=32)
    clone.load_state_dict(old)
    assert clone._scan(state, obs).shape == (1, 100)
    torch.testing.assert_close(agent.act(state, prev, phase), clone.act(state, prev, phase))
