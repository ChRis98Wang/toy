"""Reward fusion must retain the complete objective and state/action gradients."""
from types import SimpleNamespace

import torch

from t1.task import Task


def test_reward_fullgraph_and_live_curriculum(monkeypatch):
    task = Task(toys=1, waypoint_mode="fan")
    task.forward_start = True
    n = 5
    p = torch.tensor([[.11, .03, .37]]).repeat(n, 1)
    R = torch.eye(3).repeat(n, 1, 1)
    q = task.home.repeat(n, 1)
    v = torch.zeros_like(p)
    before = p, R, v, v, q, q * 0
    after = tuple(t.clone().requires_grad_() for t in before)
    with torch.no_grad():
        after[0][:, 0] += .002
        after[4][:, 0] += .01
    a = torch.full((n, 12), .12, requires_grad=True)
    phase = torch.linspace(.1, .9, n)
    c = torch.full((n, 4), .2)
    c1 = torch.full_like(c, .6, requires_grad=True)
    route = torch.tensor([[1., .4, .36, 0., 0., 0.]]).repeat(n, 1)

    def evaluate():
        result = task.reward(before, after, a, a.detach() * 0, phase, c, c1,
                             route=route, return_endpoint=True)
        grads = torch.autograd.grad(result[0].sum(), (*after[:5], a, c1))
        return result, grads

    reference = evaluate()
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm)
        return gm.forward

    fn = torch.compile(Task._reward_terms.__wrapped__, backend=backend, fullgraph=True, dynamic=True)
    monkeypatch.setattr(Task, "_reward_terms", fn)
    task._reward_schedule = SimpleNamespace(
        gait=torch.tensor(1.), approach=torch.tensor(1.), target=torch.tensor(1.),
    )
    torch.testing.assert_close(evaluate(), reference)
    task._reward_schedule.gait.fill_(.1)
    changed, _ = evaluate()
    assert (changed[0] > reference[0][0]).any()
    assert len(graphs) == 1
