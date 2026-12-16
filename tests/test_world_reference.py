"""Waypoint, closed-loop IK, state hand-off and archive compatibility."""

import pytest
import torch

from qyro_t1.guidance import Guidance
from t1 import robot, world_reference as ref
from t1.eth.rotations import so3_exp
from t1.learner import Learner
from t1.task import Task


def state(task):
    p = torch.tensor([[0., 0., .38]])
    q = task.home[None].clone()
    return p, torch.eye(3)[None], p * 0, p * 0, q, q * 0


def test_waypoint_yaw_clip_and_network_dimensions():
    t = Task(toys=0)
    S = state(t)
    S[0][0, :2] = torch.tensor([.12, 1.])
    S[1][0, :2, :2] = torch.tensor([[0., -1.], [1., 0.]])
    a, phase = torch.zeros(1, 12), torch.zeros(1)
    obs = t.proprio(S, a, phase, torch.tensor([1.26]))
    assert obs.shape == (1, 56)
    torch.testing.assert_close(obs[:, 51:], torch.tensor([[-1., -3., -1., 0., 1.26]]))
    S[0][0, 0] = -12.
    cmd = t.waypoint(S, torch.tensor([-1.]))
    torch.testing.assert_close(cmd[:, :2].norm(dim=-1), torch.tensor([5.]))
    assert cmd[0, -1] == 0.
    agent = Learner(t, "cpu", hidden=16)
    assert agent.fpm.net[0].in_features == 56
    assert agent.policy.net[0].in_features == 56 + 4 * len(t.patch) + 16
    assert agent.critic.net[0].in_features == agent.policy.net[0].in_features + 57
    assert agent.wm.in_dim == 188 and agent.wm.net[-1].out_features == 892


def test_locked_target_survives_base_motion_and_full_rotation():
    task = Task(toys=0)
    guide = Guidance(task, 1)
    S = state(task)
    guide.act(S, torch.tensor([.035]))
    goal = guide.target_xy[:, [0, 3]].clone()
    start = guide.held[:, [0, 3], 3:6].clone()
    S[0][0] += torch.tensor([.024, -.012, .002])
    S[1][:] = so3_exp(torch.tensor([[.025, -.038, .06]]))
    phase = torch.tensor([.425])  # first 20 ms interval crossing scheduled touchdown
    action = guide.act(S, phase)
    assert not guide.blocked.any()
    torch.testing.assert_close(guide.held[:, [0, 3], 3:6], start)
    torch.testing.assert_close(guide.target_xy[:, [0, 3]], goal)
    q = S[4].clone()
    q[:, robot.ACTUATED_INDICES] = task.targets(task.advance(phase), action)
    actual = robot.feet(*S[:2], q)[:, [0, 3]]
    torch.testing.assert_close(actual[..., :2], goal, atol=1e-5, rtol=0.)
    assert actual[..., 2].abs().max() < 1e-5
    guide.reset([0])
    assert not guide.held.any() and torch.isnan(guide.target_xy).all()


def test_real_and_imagined_commands_share_snapshot_and_clock(monkeypatch):
    task = Task(toys=0)
    agent = Learner(task, "cpu", hidden=16)
    agent.policy_batch = 1
    S = state(task)
    plan = ref.prepare(task, S, torch.tensor([.035]))
    S[0][0, 1] += .01
    phase = torch.tensor([.18])
    prev, left = torch.zeros(1, 12), torch.tensor([.06])
    actual = agent.act(S, prev, phase, plan, remaining=left)
    args = dict(s=tuple(x[None] for x in S), phase=phase[None], prev_action=prev[None],
                held=plan[None], remaining=left[None], contact=torch.ones(1, 1, 4),
                done=torch.zeros(1, 1, dtype=torch.bool))
    times, actions = [], []
    hook = agent.policy.register_forward_pre_hook(lambda m, xs: times.append(xs[0][0, -1]))
    step = agent.wm.step_full

    def observe(*xs):
        actions.append(xs[2])
        return step(*xs)

    monkeypatch.setattr(agent.wm, "step_full", observe)
    try:
        loss, features, _, alive, _ = agent._imagine(args)
    finally:
        hook.remove()
    assert len(actions) == 32 and alive[:, 0].sum() == 3
    torch.testing.assert_close(actions[0], actual)
    torch.testing.assert_close(torch.stack(times[:4]), torch.tensor([.06, .04, .02, 0.]))
    torch.testing.assert_close(features[:, 0, 55], torch.stack(times))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in agent.policy.parameters())


def test_old_models_use_old_command_for_evaluation_only():
    t = Task(toys=0)
    old = Learner(t, "cpu", hidden=16)
    old._build(16, .0003, legacy=False, old_command=True)
    clone = Learner(t, "cpu", hidden=16)
    clone.load_state_dict(old.state_dict())
    assert clone.proprio_dim == 54 and not clone.world_ik
    S = state(t)
    obs = clone.proprio(S, torch.zeros(1, 12), torch.zeros(1))
    torch.testing.assert_close(obs[:, -3:], torch.tensor([[.20, 0., 0.]]))
    with pytest.raises(ValueError, match="evaluation-only"):
        clone.update({})
    with pytest.raises(ValueError, match="evaluation-only"):
        clone._imagine({})


def test_clearance_ablation_without_toys_preserves_nominal_motion():
    t = Task(toys=0)
    guide = Guidance(t, 1)
    for phase in (.035, .17, .31, .42, .75):
        a = guide.act(state(t), torch.tensor([phase]), placement=False)
        assert torch.count_nonzero(a) == 0 and not guide.blocked.any()
