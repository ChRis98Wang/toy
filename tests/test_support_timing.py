"""Check the shared simulator / BPTT objective on T1 training gaits."""

import torch

from t1 import gait_cost, robot
from t1.learner import Learner
from t1.task import Task


TRAINING = dict(gait="cat-smooth", reward_profile="stable-progress")


def test_reference_stays_inside_body_frame_envelope_during_weight_transfer():
    task = Task(toys=0, **TRAINING)
    phase = torch.arange(200) / 200
    q = task.home.repeat(len(phase), 1)
    q[:, robot.ACTUATED_INDICES] = task.gait.reference(phase)
    p = torch.tensor([[1.5, -.2, .4]])
    R = torch.tensor([[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]])
    xy = gait_cost.local_feet(robot.feet(p, R, q)[..., :2], p, R)
    env = task.envelope
    torch.testing.assert_close(env.span, torch.tensor([.33230, .26843, .360]))
    assert env.cost(xy).max() == 0.
    assert env.cost(env.center + torch.tensor([0., .10])) > 0.  # same width, one leg too far out
    assert env.cost(env.center[[1, 0, 3, 2]]) > 0.  # crossed feet


def test_both_pairs_and_excess_length_have_restoring_gradients():
    task = Task(toys=0, **TRAINING)
    env = task.envelope
    xy = env.center.repeat(3, 1, 1)
    xy[0, :2, 1] += torch.tensor([.10, -.10])
    xy[1, 2:, 1] += torch.tensor([.10, -.10])
    xy[2, :, 0] += torch.tensor([.16, .16, -.16, -.16])
    xy.requires_grad_()
    cost = env.cost(xy)
    assert (cost > 0.).all()
    assert cost[1] > cost[0]
    grad, = torch.autograd.grad(cost.sum(), xy)
    moved = xy != env.center
    assert ((grad * (xy - env.center))[moved] > 0.).all()


def test_phase_retains_fk_gradients_for_stuck_and_hovering_wheels():
    expected = torch.tensor([[1., 0., 1., 0.]])
    c = torch.tensor([[1., 0., 0., 1.]])
    z = torch.tensor([[0., .060, .060, .0]], requires_grad=True)
    dz, = torch.autograd.grad(gait_cost.phase_cost(expected, c, z), z)
    assert dz[0, 2] > 0 and dz[0, 3] < 0 and not dz[0, :2].any()
    assert not gait_cost.phase_cost(expected, expected, .04 * (1. - expected)).any()


def test_cat_delayed_touchdown_does_not_pull_the_swing_foot_down():
    gait = Task(toys=0, **TRAINING).gait
    # First four beats start with RL, FL, RR, FR in swing.
    expected, _ = gait.contact_clock(torch.arange(4) * .25 + .15)
    order = torch.tensor([2, 0, 3, 1])
    torch.testing.assert_close(expected, 1. - torch.eye(4)[order])
    c = expected.clone()
    c[torch.arange(4), order.roll(1)] = 0.  # previous swing leg is still unloaded
    c.requires_grad_()
    cost = gait_cost.coordination_cost(gait, expected, c)
    dc, = torch.autograd.grad(cost.sum(), c)
    assert (cost > 0.).all() and (cost < 1.).all()
    assert not gait_cost.coordination_cost(gait, expected, expected).any()
    assert (dc[torch.arange(4), order.roll(1)] < 0.).all()
    assert not dc[torch.arange(4), order].any()
    # Replanting the wrong leg cannot repair the handoff.
    torch.testing.assert_close(cost, gait_cost.coordination_cost(gait, expected, c + 1. - expected))


def test_costs_reach_reward_without_requiring_a_touchdown_event():
    task = Task(toys=0, **TRAINING)
    p = torch.tensor([[0., 0., .38]])
    q = task.home[None].clone()
    q[:, [0, 3, 6, 10]] = torch.tensor([.25, -.25, .25, -.25])
    q.requires_grad_()
    s = p, torch.eye(3)[None], p * 0., p * 0., q, q * 0.
    a, c = torch.zeros(1, 12), torch.zeros(1, 4, requires_grad=True)
    args = s, s, a, a, torch.tensor([.25]), c, c
    reward, _, _, info = task.reward(*args)
    keys = ("spread_cost", "phase_cost", "coordination_cost")
    assert not info["touchdown"].any()
    for name in keys:
        weight, = torch.autograd.grad(reward.sum(), info[name], retain_graph=True)
        torch.testing.assert_close(weight, -torch.ones_like(weight))
    dq, = torch.autograd.grad(info["spread_cost"].sum(), q)
    assert (dq[0, [0, 6]] > 0).all() and (dq[0, [3, 10]] < 0).all()
    assert not dq[0, [9, 13]].any()
    task.reward_profile = "legacy"
    assert not set(keys).intersection(task.reward(*args)[-1])


def test_final_rear_width_reaches_first_ik_residual_over_32_steps(monkeypatch):
    # Isolate the last cost, with a controlled WM response to the RL roll action.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        task = Task(toys=0, **TRAINING)
        agent = Learner(task, "cpu", hidden=16)
    agent.policy_batch = 1
    with torch.no_grad():
        agent.wm.net[0].weight.zero_()
        agent.wm.net[0].weight[0, -26 + 6] = 1.
        agent.wm.net[-1].weight[12 + 6, 0] = .001
        agent.critic.net[-1].weight.zero_()
        agent.critic.net[-1].bias.zero_()
    for module in (agent.wm, agent.critic, agent.fpm):
        module.requires_grad_(False)
    p = torch.tensor([[[0., 0., .38]]])
    q = task.home[None, None].clone()
    q[..., 6] = .30
    state = p, torch.eye(3)[None, None], p * 0, p * 0, q, q * 0
    batch = dict(s=state, prev_action=torch.zeros(1, 1, 12), phase=torch.zeros(1, 1),
                 contact=torch.ones(1, 1, 4), done=torch.zeros(1, 1, dtype=torch.bool))
    reward = task.reward
    residuals = []

    def isolate(*args, **kwargs):
        score, done, _, info = reward(*args, **kwargs)
        score = -info["spread_cost"] if len(residuals) == 32 else torch.zeros_like(score)
        return score, done, torch.zeros_like(done), info

    monkeypatch.setattr(task, "reward", isolate)
    handle = agent.policy.register_forward_hook(lambda _m, _x, y: residuals.append(y))
    try:
        loss = agent._imagine(batch)[0]
    finally:
        handle.remove()
    assert len(residuals) == 32 and loss > 0
    first, = torch.autograd.grad(loss, residuals[0], retain_graph=True)
    actor, = torch.autograd.grad(residuals[0], agent.policy.net[-1].weight, grad_outputs=first)
    assert first[0, 6].abs() > 1e-7 and actor.norm() > 1e-7 and torch.isfinite(actor).all()
