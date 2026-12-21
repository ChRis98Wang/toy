"""Check the schedule at update boundaries and on the real reward graph."""

import pytest
import torch

from t1.gait_cost import TrainingSchedule
from t1.task import Task


@pytest.mark.parametrize("iteration,gait,target,approach,allow_demote", [
    (1, .2, .1, .2, False),
    (1000, .2, .1, .2, False),
    (1001, .2002, .10025, .20025, True),
    (2000, .4, .35, .45, True),
    (3000, .6, .6, .7, True),
    (4000, .8, .8, .85, True),
    (5000, 1., 1., 1., True),
    (5001, 1., 1., 1., True),
])
def test_schedule(iteration, gait, target, approach, allow_demote):
    schedule = TrainingSchedule.for_update(iteration)
    assert (schedule.gait, schedule.target, schedule.approach) == pytest.approx((gait, target, approach))
    assert schedule.allow_demote is allow_demote


def test_warmup_only_scales_the_five_new_costs():
    task = Task(toys=16, gait="cat-smooth", reward_profile="stable-progress")
    p = torch.tensor([[.8, 0., .38]])
    q = task.home[None].clone()
    q[:, [0, 3, 6, 10]] = torch.tensor([.25, -.25, .25, -.25])
    q.requires_grad_()
    state = p, torch.eye(3)[None], p * 0., p * 0., q, q * 0.
    a, c = torch.zeros(1, 12), torch.zeros(1, 4, requires_grad=True)
    args = state, state, a, a, torch.tensor([.25]), c, c
    full, done, cut, info = task.reward(*args)
    task.schedule = TrainingSchedule.for_update(1)
    early, new_done, new_cut, raw = task.reward(*args)
    torch.testing.assert_close(new_done, done)
    torch.testing.assert_close(new_cut, cut)
    weights = dict(spread_cost=.2, phase_cost=.2, coordination_cost=.2,
                   target_window_cost=.1, approach_cost=.2)
    delta = torch.zeros_like(early)
    for key, scale in weights.items():
        torch.testing.assert_close(raw[key], info[key])
        grad, = torch.autograd.grad(early.sum(), raw[key], retain_graph=True)
        torch.testing.assert_close(grad, torch.full_like(grad, -scale))
        delta += (1. - scale) * raw[key]
    torch.testing.assert_close(early - full, delta, atol=2e-6, rtol=1e-5)
    assert delta.item() > 0
