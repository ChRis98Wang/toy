"""M2 CPU tests. Use measured T1 dimensions, but no simulator or robot assets."""
import math

import pytest
import torch

from planc_ppo.foothold import pairs, safe_landing
from planc_ppo.plan import Planner, _stance_wheels, allocate
from planc_ppo.reference import kinematics, rotate, swing


def scene(n=2):
    base = torch.tensor([0., 0., .4]).repeat(n, 1)
    feet = torch.tensor([[.12, .16615, 0.], [.12, -.16615, 0.],
                         [-.22, .134065, 0.], [-.22, -.134365, 0.]]).repeat(n, 1, 1)
    state = torch.zeros(n, 11)
    state[:, 2] = .32
    state[:, 3] = .20
    return base, torch.zeros(n), feet, torch.empty(n, 0, 6), torch.full((n,), .20), state


def mask(n):
    return torch.tensor([[1, 0, 0, 1]], dtype=torch.bool).repeat(n, 1)


def advance(p, floor=None, hit=None):
    clear = torch.zeros(len(p.ids), 10, 4)
    return p.step(clear if floor is None else floor, clear.bool() if hit is None else hit)


def launched(n=2):
    p = Planner(n, "cpu")
    p.reset(p.ids)
    p.prepare(*scene(n))
    advance(p)
    p.prepare(*scene(n))
    assert torch.equal(p.valid, mask(n)), p.reason
    return p


@pytest.mark.parametrize("dt", [.20, .24, .28])
def test_continuous_bezier(dt):
    start = torch.tensor([[.1, .2, 0.]], dtype=torch.float64)
    goal = start + torch.tensor([[.12, -.03, 0.]])
    duration = start.new_tensor(dt)
    def at(t):
        return swing(start, goal, start.new_tensor(t), duration, .079)
    for endpoint, t in [(start, 0.), (goal, dt)]:
        p, v = at(t)
        torch.testing.assert_close(p, endpoint)
        assert not v.any()
    assert at(.5*dt)[0][0, 2] == pytest.approx(.079)
    t, h = dt*.37, 1.e-5
    torch.testing.assert_close((at(t+h)[0]-at(t-h)[0])/(2*h), at(t)[1])


def test_projected_cylinder_extents_and_boundary():
    feet = torch.zeros(4, 4, 3)
    yaw = torch.tensor([0., math.pi/2, 0., 0.])
    toy = torch.tensor([[[.025, 0., .003, .002, .03, 1.]],
                        [[.025, 0., .003, .002, .03, 1.]],
                        [[.067, 0., .002, .002, .03, 2.]],
                        [[0., 0., 1., 1., 1., 0.]]])
    assert safe_landing(feet, yaw, toy).tolist() == [
        [False]*4, [True]*4, [True, True, False, False], [True]*4]


def test_mirrored_goals_and_ik_at_rotated_base():
    b, y, f, toys, s, _ = scene()
    y[1] = math.pi / 2
    f = rotate(f, y)
    active = mask(2)
    active[1] = ~active[0]
    goals, ok, _, height = pairs(b, y, f, active, toys, s, s + .05)
    assert ok.all() and goals.shape == (2, 4, 4, 3)
    assert (height[:, 0][active] == .079).all()
    local = rotate(goals[:, 0], -y)
    mirror = local[1, [1, 0, 3, 2]] * torch.tensor([1., -1., 1.])
    # The MJCF rear legs differ laterally by 0.30 mm.
    torch.testing.assert_close(local[0], mirror, atol=.00031, rtol=0.)
    valid, axis, J = kinematics(b, y, f, jacobian=True)
    assert valid.all()
    assert J.shape == (2, 4, 3, 3) and J.isfinite().all()
    torch.testing.assert_close(axis[1, :, 0], -torch.ones(4))
    f[:, 2, 2] -= .6
    assert not kinematics(b, y, f)[0][:, 2].any()


def test_clearance_and_no_partial_commit():
    b, y, f, _, s, state = scene(3)
    toys = torch.tensor([[[.158,.16615,.003,.005,.06,1]],
                         [[0.,0.,2.,2.,.05,1]],
                         [[.158,.16615,.003,.005,.01,1]]])
    p = Planner(3, "cpu")
    advance(p)
    p.prepare(b, y, f, toys, s, state)
    assert p.blocked.tolist() == [False, True, False]
    assert not p.valid[1].any() and not p.plan_id[1].any()
    assert not p.goal_w[1].any() and not p.forces[1].any()
    assert p.height[0,0] > p.height[2,0] == .079


def test_touchdown_replans_load_and_com():
    b, y, f, toys, s, state = scene(1)
    p = Planner(1, "cpu")
    active, until = mask(1), s+.05
    goals, ok, _, _ = pairs(b, y, f, active, toys, s, until)
    goals = goals[:, :1].repeat(1, 3, 1, 1)
    goals[0, :, 0, 1] += torch.tensor([0., -.03, .03])
    result = allocate(b, y, f, goals, active, state[:,3:6], until, state, {}, ok[:,:3],
                      p.times, p.dt, p.duty, p.frequency, {})
    assert result.feasible.all(), result.reason
    assert not result.forces[:, :, 2:13, [0,3]].any()
    assert (result.forces[:, :, 13:, 0, 2] > 0.).any(2).all()
    assert not result.forces[:, :, 17:, [1,2]].any()
    # Both shifted left-front anchors affect the solved load and integrated state.
    for values in (result.forces[0, :, 13:], result.rom_state[0, :, 14:, :3]):
        assert not torch.allclose(values[0], values[1])
        assert not torch.allclose(values[0], values[2])
    assert (result.points[0, :, -1, 3, 0] > goals[0, :, 3, 0]).all()


def test_stance_transient_starts_measured_and_cannot_hide_excess_slip():
    b, y, f, toys, s, state = scene()
    v = torch.tensor([[[.55,.33,0.], [.56,-.32,0.]]]).repeat(2,1,1)
    v[1,:,1] = 3.
    omega = torch.tensor([0.,-2.,0.]).repeat(2,2,1)
    geo = dict(hub_velocity=v, carrier_omega=omega)
    vel, rate = _stance_wheels(state, y, geo, torch.tensor([0.,.02,.2]), {})
    torch.testing.assert_close(vel[:,0,0], v)
    torch.testing.assert_close(rate[:,0,0], omega)
    assert (vel[:,0,-1,:,1].abs() < 1.e-5).all()
    assert vel[1,0,1,0,1] > 1.5
    p = Planner(2, "cpu")
    advance(p)
    p.prepare(b,y,f,toys,s,state,geo)
    assert p.blocked.tolist() == [False, True], p.reason


def test_goal_lock_and_asynchronous_reset():
    p = launched()
    initial, td = p.goal_w.clone(), p.t_td.clone()
    b, y, f, toys, s, state = scene()
    advance(p)
    b[:,0] += .2
    y[:] = .3
    p.prepare(b,y,f,toys,s,state)
    torch.testing.assert_close(initial, p.goal_w)
    torch.testing.assert_close(td, p.t_td)
    p.reset(torch.tensor([0]), .5)
    assert p.episode_id.tolist() == [2, 1]
    assert not p.plan_id[0].any() and not p.valid[0].any()
    assert p.valid[1].tolist() == [True, False, False, True]
    torch.testing.assert_close(initial[1], p.goal_w[1])
    assert p.time.tolist() == pytest.approx([0.,.04])


def test_ten_substeps_first_event_toy_and_missed_contact():
    p = launched(4)
    floor = torch.zeros(4,10,4)
    hit = floor.bool()
    # First tick straddles planned lift. Six low-load samples aren't enough.
    advance(p)
    floor[0,4:,0] = 1.
    floor[1,6:,0] = 1.
    floor[2,6:,0] = 1.
    hit[2,5,0] = True
    events = advance(p, floor, hit)
    assert events["touchdown"][:,0].tolist() == [False, True, False, False]
    assert events["touchdown_substep"][:,0].tolist() == [-1,6,-1,-1]
    assert events["early"][1,0] and p.scored[1,0]
    assert events["hit"][2,0] and events["missed"][2,0]
    assert not advance(p, floor)["touchdown"].any()
    for _ in range(10):
        advance(p)
    late = advance(p, torch.ones_like(floor))
    assert late["late"][3,0]
    assert not late["touchdown"][1:3,0].any()
    p = launched()
    for _ in range(15):
        assert not advance(p)["missed"].any()
    assert torch.equal(advance(p)["missed"], mask(2))
    assert not advance(p)["missed"].any()


def test_stop_restart_and_nonstandard_initial_phase():
    p = Planner(2, "cpu")
    p.reset(p.ids, torch.tensor([.12, .5]))
    b, y, f, toys, s, state = scene()
    s[1] = 0.
    for _ in range(18):
        p.prepare(b,y,f,toys,s,state)
        assert not p.valid[1].any()
        assert (p.references(after=True)[2][:,2] > .25).all()
        advance(p)
    assert p.plan_id[0].sum() == 2
    assert not p.plan_id[1].any()
