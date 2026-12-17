"""Waypoint, closed-loop IK, state hand-off and archive compatibility."""

import pytest
import torch

from qyro_t1.guidance import Guidance
from t1 import robot, world_reference
from t1.eth.foothold import FootholdPredictor
from t1.eth.networks import Critic, Policy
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
    assert agent.policy.net[0].in_features == 56 + 4 * len(t.patch) + 8 == 388
    assert agent.critic.net[0].in_features == 388 + 50 + 4 + 8 + 3 == 453
    assert agent.wm.in_dim == 312 and agent.wm.net[-1].out_features == 932


@pytest.mark.parametrize("leg,beat", [(2, 0.), (0, .25), (3, .50), (1, .75)])
def test_locked_target_survives_base_motion_and_full_rotation(leg, beat):
    task = Task(toys=0)
    guide = Guidance(task, 1)
    S = state(task)
    guide.act(S, torch.tensor([beat + .01]))
    goal = guide.target_xy[:, [leg]].clone()
    start = guide.held[:, [leg], 3:6].clone()
    S[0][0] += torch.tensor([.024, -.012, .002])
    S[1][:] = so3_exp(torch.tensor([[.025, -.038, .06]]))
    phase = torch.tensor([beat + .22])  # first 20 ms interval crossing scheduled touchdown
    action = guide.act(S, phase)
    assert not guide.blocked.any()
    torch.testing.assert_close(guide.held[:, [leg], 3:6], start)
    torch.testing.assert_close(guide.target_xy[:, [leg]], goal)
    q = S[4].clone()
    q[:, robot.ACTUATED_INDICES] = task.targets(task.advance(phase), action)
    actual = robot.feet(*S[:2], q)[:, [leg]]
    torch.testing.assert_close(actual[..., :2], goal, atol=1e-5, rtol=0.)
    assert actual[..., 2].abs().max() < 1e-5
    guide.reset([0])
    assert not guide.held.any() and torch.isnan(guide.target_xy).all()


def test_real_and_imagined_commands_share_snapshot_and_clock(monkeypatch):
    task = Task(toys=0)
    agent = Learner(task, "cpu", hidden=16)
    agent.policy_batch = 1
    S = state(task)
    plan = task.aim(*S[:2], torch.tensor([.035]))
    S[0][0, 1] += .01
    phase = torch.tensor([.18])
    prev, left = torch.linspace(-.2, .2, 12)[None], torch.tensor([.06])
    # The critic may score a planned landing. No IK actions in the WM loop.
    def forbidden(*args, **kwargs):
        raise AssertionError("Imagination must execute the same direct policy as rollout")

    monkeypatch.setattr(world_reference, "prepare", forbidden)
    monkeypatch.setattr(world_reference, "compose", forbidden)
    monkeypatch.setattr(task.gait, "reference", forbidden)
    actual = agent.act(S, prev, phase, plan, remaining=left)
    expected = agent._critic_features(S, prev, phase, torch.ones(1, 4), held=plan, remaining=left)
    args = dict(s=tuple(x[None] for x in S), phase=phase[None], prev_action=prev[None],
                held=plan[None], remaining=left[None], contact=torch.ones(1, 1, 4),
                done=torch.zeros(1, 1, dtype=torch.bool))
    observations, actions, previous = [], [], []
    hook = agent.policy.register_forward_pre_hook(lambda m, xs: observations.append(xs[0]))
    step = agent.wm.step_full

    def observe(*xs):
        actions.append(xs[2])
        previous.append(xs[3])
        return step(*xs)

    monkeypatch.setattr(agent.wm, "step_full", observe)
    try:
        loss, features, _, alive, _ = agent._imagine(args)
    finally:
        hook.remove()
    assert len(actions) == 32 and alive[:, 0].sum() == 3
    torch.testing.assert_close(actions[0], actual)
    torch.testing.assert_close(features[0], expected)
    torch.testing.assert_close(torch.stack(previous), torch.stack([prev, *actions[:-1]]))
    obs = torch.stack(observations)
    torch.testing.assert_close(obs[..., 37:49], torch.stack(previous))
    torch.testing.assert_close(obs[:4, 0, 55], torch.tensor([.06, .04, .02, 0.]))
    torch.testing.assert_close(features[..., :56], obs)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in agent.policy.parameters())


@pytest.mark.parametrize("proprio,extra,contract", [
    (54, 100, None),                  # legacy 5x5 patches
    (54, 340, None),                  # old three-value command
    (56, 340, "world_ik_v1"),         # IK residuals and planned deltas
    (56, 332, None),                  # untagged even with the right shapes
    (56, 332, "world_ik_v1"),         # wrong meaning even with the right shapes
    (56, 340, "direct_joint_v1"),     # relabelled residual policy
    (54, 332, "direct_joint_v1"),     # wrong command despite matching scan
])
def test_incompatible_policy_archives_are_rejected(proprio, extra, contract):
    agent = Learner(Task(toys=0, precision=extra != 100), "cpu", hidden=16)
    archive = agent.state_dict()
    legacy = extra == 100
    hidden = (16, 16) if legacy else (512, 256, 128)
    archive["policy"] = Policy(proprio, extra, hidden).state_dict()
    archive["fpm"] = FootholdPredictor(proprio, (16, 16) if legacy else (128, 128)).state_dict()
    if extra != 332:
        critic_dim = proprio + 50 + 4 + (0 if legacy else extra + 3)
        archive["critic"] = Critic(critic_dim, hidden[:2]).state_dict()
    if contract is None:
        archive.pop("action_contract")
    else:
        archive["action_contract"] = contract
    with pytest.raises(ValueError):
        agent.load_state_dict(archive)


def test_clearance_ablation_without_toys_preserves_nominal_motion():
    t = Task(toys=0)
    guide = Guidance(t, 1)
    for phase in (.035, .17, .31, .42, .75):
        clock = torch.tensor([phase])
        a = guide.act(state(t), clock, placement=False)
        assert not guide.blocked.any()
        next_phase = t.advance(clock)
        torch.testing.assert_close(a, t.reference_action(next_phase))
        torch.testing.assert_close(t.targets(next_phase, a), t.gait.reference(next_phase))
