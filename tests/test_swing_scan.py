"""Inspect the real Actor input, imagination, swept approach and locked placement."""

import torch

from t1 import contact_geometry as geometry
from t1.foot_scan import scan_metrics
from t1.learner import Learner
from t1.task import Task


TRAINING = dict(gait="cat-smooth", reward_profile="stable-progress")


def test_scan_pitch_yaw_and_actor_in_real_and_imagined_steps():
    task = Task(toys=1, **TRAINING)
    agent = Learner(task, "cpu", hidden=16)
    agent.policy_batch = 1
    assert scan_metrics(agent, training=True) == dict(
        actor_input_dim=396, foot_scan_dim=324, foot_scan_side=9, foot_scan_spacing_m=.025,
    )
    tick = torch.arange(-4, 5) * .025
    grid = torch.cartesian_prod(tick, tick)
    torch.testing.assert_close(task.patch, grid)
    p = torch.tensor([[1., 0., .38]])
    R = torch.tensor([[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]])
    q = task.home[None]
    s = p, R, p * 0., p * 0., q, q * 0.
    phase, prev = torch.tensor([.2]), torch.zeros(1, 12)
    # A ramp exposes wrong ordering, centres and pitch even on otherwise flat ground.
    ix, iy = torch.meshgrid(torch.arange(task.hm.h.shape[0]), torch.arange(task.hm.h.shape[1]), indexing="ij")
    task.hm.h.copy_(.0003 * ix + .0001 * iy)
    offset = torch.tensor([.02, -.03])
    with torch.no_grad():
        agent.fpm.net[-1].weight.zero_()
        agent.fpm.net[-1].bias.copy_(offset.repeat(4))
    seen = []
    hook = agent.policy.register_forward_pre_hook(lambda _m, args: seen.append(args[1].detach().clone()))
    try:
        with torch.no_grad():
            agent.act(s, prev, phase)
            batch = dict(s=tuple(x[None] for x in s), phase=phase[None], prev_action=prev[None],
                         contact=torch.ones(1, 1, 4), done=torch.zeros(1, 1, dtype=torch.bool))
            agent._imagine(batch)
    finally:
        hook.remove()
    assert len(seen) == 33 and all(v.shape == (1, 340) for v in seen)
    xy = task.feet(s)[0, :, None, :2] + (grid + offset) @ R[0, :2, :2].T
    expected = p[0, 2] - task.hm.query(xy) - .4
    for v in seen[:2]:
        torch.testing.assert_close(v[0, :324].reshape(4, 81), expected)


def test_separate_foot_and_shank_gradients_for_both_sides():
    gap = torch.full((1, 25), .6)
    # Two feet, two front shanks, two rear wheel rims, two rear shanks.
    columns = [0, 1, 2, 5, 10, 16, 18, 19]
    gap[0, columns] = torch.linspace(.005, .025, 8)
    gradient, = torch.autograd.grad(geometry.approach_cost(gap.requires_grad_()).sum(), gap)
    assert (gradient[0, columns] < 0.).all() and torch.isfinite(gradient).all()
    assert geometry.approach_cost(gap + .1) < geometry.approach_cost(gap)


def test_late_swing_has_gradient_without_contact_and_after_large_misses():
    gait = Task(toys=0, **TRAINING).gait
    # Choose the actual FL landing phase and the same leg in mid-swing.
    phase = (1. - gait.duty - gait._leg_phase(torch.zeros(1))[0, 0]) % 1.
    plan = torch.zeros(1, 4, 7)
    plan[0, 0, 2] = 1.
    miss = torch.full((1, 4), .25, requires_grad=True)
    near = geometry.target_window_cost(gait, phase[None], plan, miss)
    assert near > 0
    grad, = torch.autograd.grad(near.sum(), miss)
    assert grad[0, 0] > 0 and not grad[0, 1:].any()
    mid = (phase - .5 * (1 - gait.duty)) % 1.
    assert not geometry.target_window_cost(gait, mid[None], plan, miss).any()
    plan[..., 6] = -1.
    assert not geometry.target_window_cost(gait, phase[None], plan, miss).any()
    landed = geometry.placement_cost(miss, plan[..., 2] > 0, torch.ones_like(miss), torch.zeros_like(miss))
    delta, = torch.autograd.grad(landed.sum(), miss)
    assert delta[0, 0] > 0 and not delta[0, 1:].any()
