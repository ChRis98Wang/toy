"""Check steering commands and the common real/imagination objective."""

import math

import torch

from t1.course import FINISH
from t1.task import DT, Task


def state(task, xy, yaw=0., velocity=(0., 0.)):
    p = torch.cat((xy, xy.new_full((*xy.shape[:-1], 1), .4)), -1)
    rot = torch.eye(3).expand(*xy.shape[:-1], 3, 3).clone()
    rot[..., 0, 0] = rot[..., 1, 1] = math.cos(yaw)
    rot[..., 1, 0], rot[..., 0, 1] = math.sin(yaw), -math.sin(yaw)
    v = p.new_tensor((*velocity, 0.)).expand_as(p)
    q = task.home.expand(*xy.shape[:-1], -1)
    return p, rot, v, torch.zeros_like(p), q, torch.zeros_like(q)


def transition(task, start, end, route, **kwargs):
    a, c = torch.zeros(len(start), 12), torch.ones(len(start), 4)
    return task.reward(state(task, start, **kwargs), state(task, end, **kwargs),
                       a, a, torch.zeros(len(start)), c, c, route=route)


def test_fan_command_mirrors_rotates_and_keeps_eth_shape():
    task = Task(toys=0)
    # Exercise both rollout axes. Extra sampler state must not enter the policy.
    xy = torch.zeros(3, 2, 2)
    left = math.pi / 6
    x = .6 * math.cos(left)
    route = torch.tensor([[x, .3, left, 0., 0., 10.], [x, -.3, -left, 0., 0., 20.]])
    route = route.expand(3, 2, 6)
    obs = task.proprio(state(task, xy), torch.zeros(3, 2, 12), torch.zeros(3, 2),
                       torch.tensor([2., -1.]), route=route)
    assert obs.shape == (3, 2, 56)
    expected = torch.tensor([[x, .3, .5, math.cos(left), 2.], [x, -.3, -.5, math.cos(left), 0.]])
    torch.testing.assert_close(obs[..., -5:], expected.expand(3, 2, 5))
    cmd = task.waypoint(state(task, xy, yaw=left), route=route)
    torch.testing.assert_close(cmd[:, 0], torch.tensor([[.6, 0., 0., 1., 18.]]).expand(3, 5))
    fixed = task.waypoint(state(task, xy), route=None)
    torch.testing.assert_close(fixed, torch.tensor([3.12, 0., 0., 1., 18.]).expand(3, 2, 5))


def test_fan_signed_progress_and_gradient_without_rocking_credit():
    task = Task(toys=0)
    if hasattr(task, "forward_start"):
        task.forward_start = True
    start = torch.zeros(3, 2)
    end = torch.tensor([[.002, .001], [.002, -.001], [0., 0.]], requires_grad=True)
    route = torch.tensor([[.6, .3, math.atan(.5), 0., 0.]]).expand(3, -1)
    reward, _, _, info = transition(task, start, end, route)
    progress = info["progress_reward"]
    assert progress[0] > progress[1] > progress[2] == 0.
    reverse = transition(task, end, start, route)[3]["progress_reward"]
    assert (progress + reverse <= 1e-6).all()
    grad, = torch.autograd.grad(progress.sum(), end)
    assert torch.isfinite(reward).all() and (grad > 0).all()


def test_fan_tracks_segment_speed_heading_and_cross_track():
    task = Task(toys=0)
    angle = math.pi / 6
    vx, vy = .2 * math.cos(angle), .1
    start = torch.zeros(3, 2)
    end = start + DT * torch.tensor([vx, vy])
    x = .6 * math.cos(angle)
    route = torch.tensor([[x, .3, angle, 0., 0.], [x, -.3, -angle, 0., 0.],
                          [x, .15, angle, 0., -.15]])
    reward, _, _, info = transition(task, start, end, route, yaw=angle, velocity=(vx, vy))
    torch.testing.assert_close(info["route_along_mps"], torch.tensor([.2, .1, .2]))
    torch.testing.assert_close(info["route_yaw_error_rad"], torch.tensor([0., 2 * angle, 0.]))
    torch.testing.assert_close(info["route_progress_mps"][0], torch.tensor(.2))
    torch.testing.assert_close(info["route_cross_track_m"][2], torch.tensor(.15 * math.cos(angle)))
    assert reward[0] > reward[1] and reward[0] > reward[2]


def test_waypoint_arrival_does_not_replace_the_finish_line():
    task = Task(toys=0)
    x = FINISH + .22
    end = torch.tensor([[.7, 0.], [x + .001, .12]], requires_grad=True)
    route = torch.tensor([[.7, 0., 0., 0., 0.], [x, 0., 0., x - .7, 0.]])
    _, done, _, info = transition(task, end.detach() - torch.tensor([.002, 0.]), end, route)
    assert info["route_distance_m"][0] == 0.
    assert info["goal"].tolist() == done.tolist() == [False, True]
    grad, = torch.autograd.grad(info["progress_reward"].sum(), end)
    assert torch.isfinite(grad).all()


def test_only_fan_uses_wider_outside_threshold():
    straight, fan = Task(toys=0), Task(toys=0, waypoint_mode="fan")
    assert fan.half_width > straight.half_width
    mid = (straight.half_width + fan.half_width) * .5 - .14
    xy = torch.tensor([[.1, mid], [.1, -mid], [.1, fan.half_width - .13]])
    assert transition(straight, xy, xy, None)[3]["outside"].all()
    assert transition(fan, xy, xy, None)[3]["outside"].tolist() == [False, False, True]
