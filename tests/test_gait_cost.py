"""No motion labels: geometry, pressure to use every leg, and actor gradients."""

import torch

from t1 import gait_cost, robot
from t1.learner import Learner
from t1.sim import DT
from t1.task import Task


def test_envelope_uses_simultaneous_width_and_preserves_normal_stride():
    task = Task(toys=0)
    env = task.envelope
    torch.testing.assert_close(env.span, torch.tensor([.33230, .26843, .360]))
    # Independent diagnostic motion for a geometric sanity check, never a training input.
    phase = torch.arange(200) / 200
    q = task.home.repeat(len(phase), 1)
    q[:, robot.ACTUATED_INDICES] = task.gait.reference(phase)
    p = torch.tensor([[1.5, -.2, .4]])
    R = torch.tensor([[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]])
    xy = gait_cost.local_feet(robot.feet(p, R, q)[..., :2], p, R)
    assert env.cost(xy).max() == 0.
    torch.testing.assert_close(gait_cost.spans(xy)[:, :2], env.span[:2].expand(200, -1))
    # No width change, but both feet drift together.
    assert env.cost(env.center + torch.tensor([0., .10])) > 0.
    crossed = env.center[[1, 0, 3, 2]]
    assert env.cost(crossed) > 0.


def test_spread_pulls_in_both_pairs_and_extreme_fore_aft_reach():
    task = Task(toys=0)
    env = task.envelope
    xy = env.center.repeat(3, 1, 1)
    xy[0, :2, 1] += torch.tensor([.10, -.10])
    xy[1, 2:, 1] += torch.tensor([.10, -.10])
    xy[2, :, 0] += torch.tensor([.16, .16, -.16, -.16])
    xy.requires_grad_()
    cost = env.cost(xy)
    assert (cost > 0.).all()
    if task.gait.name == "cat-smooth":
        assert cost[1] > cost[0]
    else:
        torch.testing.assert_close(cost[1], cost[0])
    grad, = torch.autograd.grad(cost.sum(), xy)
    assert (grad * (xy - env.center) >= 0.).all()
    assert (grad[0, :2, 1].abs() > 0.).all() and (grad[1, 2:, 1].abs() > 0.).all()
    assert (grad[2, :, 0].abs() > 0.).all()


def test_phase_pressure_survives_missing_load_and_each_wheel_has_its_own_warning():
    target = torch.tensor([[1., 0., 1., 1.]])
    actual = torch.tensor([[1., 1., 0., 1.]], requires_grad=True)
    z = torch.tensor([[0., 0., .05, 0.]], requires_grad=True)
    cost = gait_cost.phase_cost(target, actual, z)
    assert cost > gait_cost.phase_cost(target, target, z * 0.)
    dc, dz = torch.autograd.grad(cost, (actual, z))
    assert dc[0, 1] > 0 and dc[0, 2] < 0 and dz[0, 2] > 0
    probe = torch.full((1, 25), .5)
    probe[:, [0, 5, 10, 17]] = torch.tensor([.001, .008, .015, .022])
    probe.requires_grad_()
    g, = torch.autograd.grad(gait_cost.approach_cost(probe), probe)
    assert (g[0, [0, 5, 10, 17]] < 0).all()


def test_scheduled_landing_gradient_needs_neither_touchdown_nor_teacher(monkeypatch):
    task = Task(toys=0)
    task.forward_start = True
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected joint reference")
    monkeypatch.setattr(task.gait, "reference", forbidden)
    monkeypatch.setattr(task.gait, "joint_targets", forbidden)
    # Determine the RL touchdown from the branch's own clock, including phase wrap.
    swing = 1. - task.gait.duty
    offset = task.gait._leg_phase(torch.tensor(0.))[2]
    phase = (swing - offset - task.gait.hz * DT) % 1.
    phases = phase + task.gait.hz * torch.tensor([0., 0., .09, -.11, 0.])
    p = torch.tensor([[0., 0., .38]]).expand(len(phases), -1)
    q = task.home.repeat(len(phases), 1).requires_grad_()
    s = (p, torch.eye(3).expand(len(p), 3, 3), p * 0, p * 0, q, q * 0)
    plan = torch.zeros(len(p), 4, 3)
    plan[:, 2, :2] = task.feet(s).detach()[:, 2, :2]
    plan[:, 2, 1] -= torch.tensor([.187, .272, .187, .187, .187])
    plan[:-1, 2, 2] = 1.
    a = torch.zeros(len(p), 12)
    air = torch.zeros(len(p), 4)
    def score(contact):
        return task.reward(s, s, a, a, phases, air, contact, decision=plan)
    reward, _, _, info = score(air)
    cost = info["landing_cost"]
    assert cost[1] > cost[0] > 0 and not cost[2:].any()
    torch.testing.assert_close(cost, score(air + 1.)[-1]["landing_cost"])
    g, = torch.autograd.grad(cost.sum(), q, retain_graph=True)
    assert (g[:2, 6] > 0).all() and not g[2:].any()
    for key, scale in (("landing_cost", -.55), ("spread_cost", -1.), ("phase_cost", -1.)):
        weight, = torch.autograd.grad(reward.sum(), info[key], retain_graph=True)
        torch.testing.assert_close(weight, torch.full_like(weight, scale))


def test_physical_and_imagined_scores_use_identical_geometry():
    task = Task(toys=16, seed=101)
    task.forward_start = True
    p = torch.tensor([[.55, .04, .38]])
    q = task.home[None].clone()
    q[:, [0, 3, 6, 10]] = torch.tensor([.25, -.25, .25, -.25])
    q.requires_grad_()
    s = p, torch.eye(3)[None], p * 0, p * 0, q, q * 0
    a, c = torch.zeros(1, 12), torch.ones(1, 4)
    args = s, s, a, a, torch.tensor([.25]), c, c
    physical = task.reward(*args)
    imagined = task.reward(*args, sweep=True)
    torch.testing.assert_close(physical[0], imagined[0])
    for key in ("spread_cost", "phase_cost", "approach_cost", "landing_cost"):
        torch.testing.assert_close(physical[-1][key], imagined[-1][key])
    grad, = torch.autograd.grad(physical[-1]["spread_cost"], q)
    assert (grad[0, [0, 6]] > 0).all() and (grad[0, [3, 10]] < 0).all()
    assert not grad[0, [9, 13]].any()


def test_final_spread_cost_backpropagates_to_first_action(monkeypatch):
    # Controlled WM perturbation of RL hip roll. Isolate the final step of the
    # actual 32-step rollout so immediate losses cannot pass this check.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        task = Task(toys=0)
        task.forward_start = True
        agent = Learner(task, "cpu", hidden=16)
    agent.policy_batch = 1
    with torch.no_grad():
        wm = agent.wm
        wm.net[0].weight.zero_()
        wm.net[0].weight[0, -26 + 6] = 1.
        wm.net[-1].weight[12 + 6, 0] = .001
        agent.critic.net[-1].weight.zero_()
        agent.critic.net[-1].bias.zero_()
    for module in (wm, agent.critic, agent.fpm):
        module.requires_grad_(False)
    p = torch.tensor([[[0., 0., .38]]])
    q = task.home[None, None].clone()
    q[..., 6] = .30
    s = p, torch.eye(3)[None, None], p * 0, p * 0, q, q * 0
    batch = dict(s=s, prev_action=torch.zeros(1, 1, 12), phase=torch.zeros(1, 1),
                 contact=torch.ones(1, 1, 4), done=torch.zeros(1, 1, dtype=torch.bool))
    reward = task.reward
    actions = []
    def isolate(*args, **kwargs):
        _, done, _, info = reward(*args, **kwargs)
        actions.append(args[2])
        score = -info["spread_cost"] if len(actions) == 32 else torch.zeros_like(done, dtype=p.dtype)
        return score, done, torch.zeros_like(done), info
    monkeypatch.setattr(task, "reward", isolate)
    loss = agent._imagine(batch)[0]
    assert len(actions) == 32 and loss > 0
    first, = torch.autograd.grad(loss, actions[0], retain_graph=True)
    actor, = torch.autograd.grad(actions[0], agent.policy.net[-1].weight, grad_outputs=first)
    assert first[0, 6].abs() > 1e-7 and actor.norm() > 1e-7 and torch.isfinite(actor).all()
