"""The trot terrain teacher must change vertical swing without moving the landing."""

import torch

from qyro_t1.guidance import Guidance
from t1 import robot
from t1.course import Toy
from t1.task import Task, ToyFootprint


def _state(task):
    # Two lanes with mirrored starts. Rotate the second course by 90 degrees.
    p = torch.tensor([[0., 0., .4], [1., 0., .4]])
    r = torch.eye(3).repeat(2, 1, 1)
    r[1, :2, :2] = torch.tensor([[0., -1.], [1., 0.]])
    q = task.home.repeat(2, 1)
    q[:, robot.ACTUATED_INDICES] = task.gait.reference(torch.tensor([.05, .55]))
    return p, r, None, None, q


def _swing_obstacle(task):
    # Centerline x=0.15 is clear at lift-off and landing. Only the swept
    # segment passes over the obstacle at its lateral edge.
    hm = task.hm
    for x, y in ((0.15, 0.188), (1.188, 0.15)):
        i = round((x - hm.ox) / hm.res)
        j = round((y - hm.oy) / hm.res)
        hm.h[i, j] = 0.06


def test_front_clearance_latched_for_ascent_and_descent():
    task = Task(toys=0)
    task.reward_profile = "trot-clearance"
    guide = Guidance(task, 2)
    state = _state(task)
    plain = Guidance(task, 2)
    _swing_obstacle(task)
    lanes, legs = [0, 1], [0, 1]
    for phase in (.067, .167, .317):
        p = torch.tensor([phase, phase + .5])
        action = guide.act(state, p, placement=False)
        assert torch.isfinite(action).all() and not guide.blocked.any()
        # The obstacle is removed after launch. Teacher keeps the same arc.
        task.hm.h.zero_()
        torch.testing.assert_close(guide.held[lanes, legs, 6], torch.full((2,), .042))
        assert torch.isnan(guide.target_xy).all()
        commanded = task.advance(p)
        nominal = task.targets(commanded, plain.act(state, p, placement=False))
        q1, q2 = state[4].clone(), state[4].clone()
        q1[:, robot.ACTUATED_INDICES] = nominal
        q2[:, robot.ACTUATED_INDICES] = task.targets(commanded, action)
        old = robot.feet(*state[:2], q1)[lanes, legs]
        new = robot.feet(*state[:2], q2)[lanes, legs]
        torch.testing.assert_close(new[:, :2], old[:, :2], atol=1e-6, rtol=0)
        assert (new[:, 2] > old[:, 2] + .005).all()
    # A new swing with no obstacle must not inherit the old arc.
    guide.act(state, torch.tensor([.63, .13]), placement=False)
    action = guide.act(state, torch.tensor([.035, .535]), placement=False)
    assert not guide.held[lanes, legs, 6].any()


def test_trot_clearance_respects_ablation_and_blocked_target():
    task = Task(toys=0)
    state = _state(task)
    p = torch.tensor([.067, .567])
    task.reward_profile = "trot-clearance"
    torch.testing.assert_close(Guidance(task, 2).act(state, p), Guidance(task, 2).act(state, p, clearance=False))
    _swing_obstacle(task)
    guide = Guidance(task, 2)
    assert guide.act(state, p, placement=False, clearance=False).count_nonzero() == 0
    task.toy_footprint = ToyFootprint([Toy("box", 0, 0, 2., 2., .06, "")], "cpu")
    guide = Guidance(task, 2)
    action = guide.act(state, p)
    assert guide.blocked.any(-1).all() and torch.isnan(guide.target_xy).all()
    assert torch.isfinite(action).all() and action.count_nonzero() == 0
