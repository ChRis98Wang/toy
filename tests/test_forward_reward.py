"""Direction checks for direct-joint continuing TGI, without any gait actions."""

import torch

from t1 import forward_reward as fw
from t1.task import Task


def test_stall_has_signed_gradient_at_rest_and_rocking_cannot_improve_it():
    v = torch.tensor([-.08, 0., .08, .20], requires_grad=True)
    r = fw.stall_reward(v)
    torch.testing.assert_close(r, v.new_tensor([-.642904, -.340308, -.110904, -.007774]))
    assert r[0] + r[2] < 2 * r[1]
    g, = torch.autograd.grad(r.sum(), v)
    assert (g > 0).all() and 3.52 < g[1] < 3.53 and g[-1] < .20


def test_unloading_is_independent_of_base_speed_and_number_of_swing_legs():
    expected = torch.tensor([[0., 1., 1., 0.], [1., 1., 0., 1.], [1., 1., 1., 1.]])
    load = torch.ones_like(expected, requires_grad=True)
    clock = fw.unloading_reward(expected, load)
    assert not clock.any()
    g, = torch.autograd.grad(clock.sum(), load)
    assert (g[expected == 0] < 0).all() and (g[expected == 1] > 0).all()
    assert (fw.unloading_reward(expected, 0 * load) <= 0.).all()
    torch.testing.assert_close(fw.unloading_reward(expected, expected), torch.tensor([.6, .6, 0.]))
    # The same slight compression must not instruct the stance legs to lift.
    z = torch.full_like(load, -.001, requires_grad=True)
    height = (1. - expected) * .08
    loss = fw.clearance_error(expected.bool(), z, height)
    gz, = torch.autograd.grad(-loss.sum(), z)
    assert (gz[expected == 0] > 0.).all() and not gz[expected == 1].any()


def test_swing_and_push_require_motion_in_the_right_frame():
    velocity = torch.zeros(8, 4, 3)
    velocity[:, 0, 0] = torch.tensor([0., .3, -.3, 0., .1, .1, .1, .1])
    velocity[5, 1, 0] = -.20  # planted front foot sliding backwards
    velocity[6, 2:, 0] = 2.  # passive wheels can roll
    velocity[7, 1, 0] = .1  # carried along with body
    velocity.requires_grad_()
    vx = torch.tensor([0., 0., 0., -.1, .1, .1, .1, .1], requires_grad=True)
    support = torch.tensor([[0., 1., 1., 1.]]).expand(len(vx), 4)

    def terms(z, c):
        return fw.stride_rewards(vx, velocity, z, support.bool(), 1. - support, support, c, c)

    swing, push = terms(.03 * (1. - support), support)
    assert swing[1] > 0. and swing[2] < 0. and swing[0] == swing[3] == swing[4] == 0.
    low = terms(support * 0, support)[0]
    assert 0. < low[1] < swing[1]
    # Near the home pose the WM only partly unloads a foot. Starting a
    # forward swing should still have an action-space direction via foot vx.
    partial = terms(support * 0 - .001, .5 + .5 * support)[0]
    low_grad, = torch.autograd.grad(partial[0], velocity)
    assert low_grad[0, 0, 0] > 0.
    assert not terms(.03 * (1. - support), torch.ones_like(support))[0].any()
    assert push[4] == push[6] > push[5] and push[7] == push[0] == 0.
    assert push[3] < 0.
    dv, df = torch.autograd.grad(swing[0] + push[0], (vx, velocity))
    assert dv[0] > 0 and df[0, 0, 0] > 0
    assert not df[:, 2:].any()


def test_continuing_objective_uses_all_terms_and_masks_failures():
    task = Task(toys=0)
    task.forward_start = True
    p = torch.tensor([[0., 0., .38]]).expand(6, 3)
    q = task.home.expand(len(p), -1)
    state = (p, torch.eye(3).expand(len(p), 3, 3), p * 0., p * 0., q, q * 0.)
    p1 = p.clone()
    p1[:, 0] = torch.tensor([0., .004, .008, -.004, .004, .004])
    p1[-1, 2] = .19
    newer = (p1, *state[1:])
    prev, phase = torch.zeros(6, 12), torch.zeros(6)
    contact = torch.ones(6, 4, requires_grad=True)
    v = torch.zeros(6, requires_grad=True)
    reward, done, _, info = task.reward(
        state, newer, prev, prev, phase, contact, contact,
        external_failure=torch.arange(6) == 4, net_vx=v,
    )
    assert done.tolist() == [False] * 5 + [True]
    torch.testing.assert_close(info["progress_reward"], torch.tensor([0., 2.25, 2.25, -2.25, 0., 0.]))
    assert not info["clock_reward"].any()
    assert reward[1] > reward[0] > reward[3]
    for term in ("stall_reward", "swing_forward_reward", "push_reward", "clock_reward"):
        assert not info[term][-2:].any()
        weight, = torch.autograd.grad(reward.sum(), info[term], retain_graph=True)
        torch.testing.assert_close(weight, torch.ones_like(weight))
    g, = torch.autograd.grad(reward.sum(), v)
    assert (g[:4] > 3.52).all() and not g[4:].any()
