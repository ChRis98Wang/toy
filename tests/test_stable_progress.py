"""Reward gradients, phase contracts and proximity shaping independent of training."""

import torch

from t1 import robot
from t1.gait import Trot
from t1.task import Task, stable_progress


def test_progress_is_signed_capped_and_requires_survival():
    dx = torch.tensor([0.0, 0.002, 0.004, 0.014, -0.002, 0.004], requires_grad=True)
    p = torch.tensor([[0., 0., 0.38]]).expand(6, 3)
    R = torch.eye(3).expand(6, 3, 3)
    failed = torch.arange(6) == 5
    alive, forward = stable_progress(dx, p, R, torch.zeros_like(p), 0.20, failed)
    torch.testing.assert_close(alive, torch.tensor([0.5] * 5 + [0.0]))
    torch.testing.assert_close(forward, torch.tensor([0., 0.75, 1.5, 1.5, -0.75, 0.]))
    forward.sum().backward()
    assert dx.grad[1] > 0 and dx.grad[3] == dx.grad[5] == 0
    assert not stable_progress(dx, p, R, torch.zeros_like(p), 0., failed)[1].any()


def test_recovery_gradient_before_hard_fall():
    p = torch.tensor([[0.004, 0., 0.29]], requires_grad=True)
    R = torch.diag(torch.tensor([1., 1., 0.91])).unsqueeze(0).requires_grad_()
    w = torch.tensor([[1.7, 0.0, 0.0]], requires_grad=True)
    alive, forward = stable_progress(p[:, 0], p, R, w, 0.20, torch.tensor([False]))
    assert 0 < alive < 0.5 and 0 < forward < 1.5
    (alive + forward).sum().backward()
    assert p.grad[0, 2] > 0 and R.grad[0, 2, 2] > 0 and w.grad[0, 0] < 0


def test_soft_clock_has_periodic_diagonals_and_a_touchdown_window():
    gait = Trot("cpu")
    phase = torch.arange(1000) / 1000
    for score in gait.contact_clock(phase):
        assert (score >= 0).all() and (score <= 1).all()
        torch.testing.assert_close(score[:, 0], score[:, 3])
        torch.testing.assert_close(score[:, 1], score[:, 2])
        torch.testing.assert_close(score[:, 0].roll(500), score[:, 1], atol=3e-6, rtol=0)
    stance, landing = gait.contact_clock(torch.tensor([0.0, 0.3, 0.5, 0.7, 1.0]))
    torch.testing.assert_close(stance[0], stance[-1])
    assert 0.4 < stance[2, 0] < 0.6 and stance[1, 0] < 0.01 and stance[3, 0] > 0.99
    assert landing[2, 0] > 0.99 and landing[1, 0] < 0.2


def test_failure_and_partial_load_cannot_earn_new_bonuses():
    task = Task(toys=0)
    p = torch.tensor([[0.004, 0, 0.38], [0.004, 0, 0.19], [0.004, 0.5, 0.38]])
    q = task.home.expand(3, -1)
    s1 = (p, torch.eye(3).expand(3, 3, 3), torch.zeros_like(p), torch.zeros_like(p), q, torch.zeros_like(q))
    s = (p - torch.tensor([0.004, 0., 0.]), *s1[1:])
    a, c = torch.zeros(3, 12), torch.full((3, 4), 0.5)
    args = s, s1, a, a, torch.zeros(3), c, c
    _, done, _, info = task.reward(*args)
    assert done.tolist() == [False, True, True]
    assert not info["touchdown_reward"].any()
    assert not info["proximity_cost"].any()
    _, _, _, blocked = task.reward(*args, external_failure=torch.tensor([True, False, False]))
    for key in ("survival_reward", "progress_reward"):
        assert info[key][0] > 0 and not info[key][1:].any()
        assert not blocked[key].any()
    task.reward_profile = "legacy"
    _, _, _, original = task.reward(*args)
    assert not original["survival_reward"].any()
    torch.testing.assert_close(original["progress_reward"], torch.full((3,), 0.008))


def test_swept_clearance_detects_an_obstacle_between_clear_endpoints():
    task = Task(toys=1)
    toy = task.toys[0]
    R = torch.eye(3).unsqueeze(0)
    q = task.home.unsqueeze(0)
    p = torch.tensor([[0., 0., 0.4]])
    sole = robot.feet(p, R, q)[0, 0]
    p += torch.tensor([toy.x, toy.y, 0.001]) - sole

    def state(x):
        return (p + torch.tensor([x, 0., 0.]), R, None, None, q, None)

    a, b = state(-0.13), state(0.13)
    assert task.path_clearance(a, a)[1] > 0.02
    assert task.path_clearance(b, b)[1] > 0.02
    assert task.path_clearance(a, b)[1] < 0
    high = (p + torch.tensor([0., 0., 0.12]), *b[1:])
    assert task.path_clearance(high, high)[1] > 0.02
    near = state(toy.a + 0.031)
    near[0].requires_grad_()
    task.path_clearance(near, near)[1].sum().backward()
    assert torch.isfinite(near[0].grad).all() and near[0].grad[0, 0] > 0
