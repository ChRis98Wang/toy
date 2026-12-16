"""Footprint avoidance, terrain adaptation and gait stability in cat-smooth."""

import pytest
import torch

from qyro_t1.guidance import Guidance
from t1 import robot
from t1.gait import Cat, SmoothCat
from t1.learner import Learner
from t1.task import Task


def test_clock_and_ik_are_continuous_at_transfers():
    g = SmoothCat("cpu")
    phase = (torch.arange(4000, dtype=torch.float64) + .5) / 4000
    stance, wave, _ = g.clock(phase)
    assert stance.sum(1).min() == 3
    assert (stance.roll(1, 0) & ~stance).nonzero()[:, 1].tolist() == [2, 0, 3, 1]
    q = torch.tensor(robot.QPOS0[7:], dtype=torch.float64).repeat(len(phase), 1)
    ref = g.reference(phase)
    q[:, robot.ACTUATED_INDICES] = ref
    foot = robot.feet(q.new_zeros(3), torch.eye(3, dtype=q.dtype), q)
    nominal_z = -g.z.double() - q.new_tensor(robot.RADII)
    torch.testing.assert_close(foot[..., 2], nominal_z + g.lift * wave, atol=2e-6, rtol=0.)
    # One command every 20 ms, including the phase wrap.
    def jerk_proxy(gait):
        dt = gait.hz * .02
        return (gait.reference(phase + dt) + gait.reference(phase - dt) - 2 * gait.reference(phase)).abs().max()
    assert jerk_proxy(g) < 0.8 * jerk_proxy(Cat("cpu"))


@pytest.mark.parametrize("leg", [0, 2])
def test_airborne_projection_is_free_but_touchdown_uses_full_outline(leg):
    task = Task(gait="cat-smooth", toys=16, seed=101)
    t = task.toys[3]
    clearance = task.landing_clearance
    R = torch.eye(3)[None]
    air = torch.zeros(1, 4)
    load = air.clone()
    load[0, leg] = 1.
    # Foot centre outside, but toe or wheel edge overlaps.
    feet = torch.zeros(1, 4, 3)
    feet[0, leg] = torch.tensor([t.x, t.y + t.a + .008, .20])
    feet.requires_grad_()
    gap = clearance.gap(feet, R)
    assert not task.toy_footprint.contains(feet[..., leg, :2]).any()
    assert gap[0, leg] < 0.
    free = clearance.cost(gap, air, air)
    assert free.item() == 0.
    assert not torch.autograd.grad(free.sum(), feet, retain_graph=True)[0].any()
    landed = clearance.cost(gap, air, load)
    holding = clearance.cost(gap, load, load)
    safe = clearance.cost(gap + .10, air, load)
    assert landed > holding > safe
    assert not clearance.cost(gap, load, air).any()
    uncertain = clearance.cost(gap, air, .3 * load)
    torch.testing.assert_close(uncertain, .3 * landed)
    grad, = torch.autograd.grad(landed.sum(), feet)
    assert torch.isfinite(grad).all()
    assert grad[0, leg, 1] < 0 and grad[0, leg, 2] == 0


def test_touchdown_event_charges_only_the_loaded_foot_at_the_endpoint():
    task = Task(gait="cat-smooth", toys=16, seed=101)
    t = task.toys[3]
    p = torch.tensor([[0., 0., .38]])
    q, R = task.home[None], torch.eye(3)[None]
    state = p, R, p * 0., p * 0., q, q * 0.
    p[..., :2] += p.new_tensor([t.x, t.y]) - task.feet(state)[..., 0, :2]
    air = torch.zeros(1, 4)
    load = air.clone()
    load[:, 0] = 1.
    a = torch.zeros(1, 12)
    phase = torch.tensor([.38])

    def evaluate(end, c):
        _, _, event, info = task.reward(state, end, a, a, phase, air, c)
        return event, info

    event, info = evaluate(state, air)
    assert not event.any() and not info["landing_overlap"].any()
    assert info["landing_toy_cost"].item() == info["landing_cost"].item() == 0.
    event, info = evaluate(state, load)
    assert event.all() and info["landing_overlap"][0, 0] and info["landing_toy_cost"].item() > 1.
    assert info["touchdown_reward"].item() <= 0.
    # Starting over the toy cannot contaminate a clear landing beyond it.
    beyond = (p + p.new_tensor([.12, 0., 0.]), *state[1:])
    _, info = evaluate(beyond, load)
    assert not info["landing_overlap"].any() and info["landing_toy_cost"].item() < .1


def test_locked_aim_matches_teacher_at_liftoff_and_releases_per_leg():
    task = Task(gait="cat-smooth", toys=16, seed=101)
    p = torch.tensor([[.52, 0., .38]])
    R = torch.eye(3)[None]
    q = task.home[None]
    state = p, R, p * 0., p * 0., q, q * 0.
    phase = torch.tensor([.012])
    guide = Guidance(task, 1)
    guide.act(state, phase)
    plan = task.aim(p, R, phase)
    torch.testing.assert_close(plan[:, 2, :2], guide.target_xy[:, 2])
    shift = torch.tensor([[.08, -.02, 0.]])
    moved = task.aim(p + shift, R, phase + .09, plan)
    torch.testing.assert_close(moved[:, 2], plan[:, 2])
    assert not torch.equal(moved[:, 0], plan[:, 0])
    released = task.aim(p + shift, R, phase + .32, plan)
    assert not torch.equal(released[:, 2], plan[:, 2])


def test_smooth_actor_raises_swing_leg_only_above_a_nearby_obstacle():
    task = Task(gait="cat-smooth", toys=0)
    agent = Learner(task, "cpu", hidden=8)
    with torch.no_grad():
        agent.policy.net[-1].weight.zero_()
        agent.policy.net[-1].bias.zero_()
    phase = torch.tensor([.125])
    p = torch.tensor([[0., 0., .38]])
    q, R = task.home[None], torch.eye(3)[None]
    state = p, R, p * 0., p * 0., q, q * 0.
    obs = task.proprio(state, torch.zeros(1, 12), phase)
    flat = torch.zeros(1, 340)
    high = flat.clone()
    high[0, 2 * 81 + 40] = -.065
    assert agent.policy(obs, flat).abs().max() == 0
    a = agent.policy(obs, high)
    assert a[:, :6].abs().max() == 0 and a[:, 9:].abs().max() == 0
    q0 = task.home.repeat(2, 1)
    q0[:, robot.ACTUATED_INDICES] = task.targets(task.advance(phase), torch.cat((a * 0., a)))
    z = robot.feet(p, R, q0)[:, 2, 2]
    assert .025 < z[1] - z[0] <= .046
    old = Learner(Task(gait="cat", toys=0), "cpu", hidden=8)
    with pytest.raises(ValueError, match="scan size"):
        agent.load_state_dict(old.state_dict())


def test_teacher_lifts_over_the_toy_and_stays_low_on_open_ground():
    task = Task(gait="cat-smooth", toys=16, seed=101)
    toy = task.toys[3]
    x = torch.tensor([[[toy.x, toy.y + .02]] * 4])
    R = torch.eye(3)[None]
    vec = torch.tensor([.09, 0.])
    rise = task.landing_clearance.lift(task, x - vec, x + vec, R)
    assert (rise > 0.).all() and (rise <= task.gait.extra_lift).all()
    flat = torch.zeros_like(x)
    assert not task.landing_clearance.lift(task, flat - vec, flat + vec, R).any()
