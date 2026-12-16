"""Numerical M3 tests using a deterministic contact stream, without a simulator."""

import pytest
import torch

from planc_ppo.rewards import CLF, CONFIG, energy, slip_costs
from planc_ppo.runtime import Runtime, DIMS, local_height, obs_groups


def standing(n=2):
    feet = torch.tensor([[.18,.16615,0.], [.18,-.16615,0.], [-.18,.134065,0.],
                         [-.18,-.134365,0.]]).repeat(n,1,1)
    base = torch.tensor([[0.,0.,.4]]).repeat(n,1)
    vec = torch.zeros_like(base)
    axle = torch.tensor([0.,1.,0.]).repeat(n,2,1)
    rom = torch.zeros(n, 11)
    rom[:, 2] = .32
    return dict(base=base, feet=feet, R=torch.eye(3).repeat(n,1,1), v=vec,
                omega=vec, q=torch.zeros(n,14), qd=torch.zeros(n,14),
                body=base[:,None], radius=torch.full((n,1),.08),
                foot_vel=torch.zeros_like(feet), rom=rom,
                geometry=dict(axle=axle, hub_velocity=torch.zeros_like(axle),
                              carrier_omega=torch.zeros_like(axle)))


def cycle(env, s, *, forces=None, flight=False, land_at=0, cop=True):
    env.obs(s, "teacher")
    env.begin(torch.zeros_like(env.previous))
    for i in range(10):
        floor = torch.full((env.n, 4), 40.)
        if flight and i < land_at:
            floor[:, 0] = 0.
        toy = torch.zeros(env.n, 17, env.toys.shape[1]) if forces is None else forces[:,i]
        center = s["feet"] + torch.tensor([.001*i,0.,0.]) if cop else None
        env.substep(floor, toy, s["feet"], center)
    return env.finish(s)


def test_privilege_boundary_and_views():
    env = Runtime(2, "cpu", torch.zeros(2,0,6))
    s = standing()
    for name, width in DIMS.items():
        obs = env.obs(s, name)
        assert obs.shape == (2, width)
        assert torch.isfinite(obs).all()
    p = env.planner
    def view(noise=0.):
        return obs_groups(s, env.speed, env.previous, torch.zeros(2,81), env.contact, p, noise)
    x = view()
    p.valid[0,0] = True
    p.t_td[0,0] = .1
    p.goal_w[0,0,1] = .03
    p.goal_w[1,:,1] = 1000.  # Invalid goals must be completely masked.
    p.phase[:] += .5
    y = view()
    assert torch.equal(x["student_a"], y["student_a"])
    assert not torch.equal(x["teacher"], y["teacher"])
    assert torch.all(y["student_b"][1, -20:] == 0.)
    assert y["student_b"][0, -19] == .03
    assert y["student_b"][0, -16] == 1.
    z = view(.02)
    assert torch.equal(y["teacher"], z["teacher"])
    assert not torch.equal(y["student_a"], z["student_a"])
    assert torch.equal(z["student_a"], z["student_b"][:, :131])


def test_thresholds_per_toy_debounce_reset_and_preserve_last():
    toys = torch.tensor([[[1.,0.,.04,.04,.04,1.],[2.,0.,.04,.04,.04,2.]]]).repeat(2,1,1)
    env = Runtime(2, "cpu", toys, strict=False)
    env.profiler.enabled = True
    s = standing()
    f = torch.zeros(2,10,17,2)
    f[0,2,8,1] = 12.
    f[0,3,5,1] = 20.
    f[1,9,0,0] = .5
    old = cycle(env, s, forces=f)
    assert not old["fail"].any()
    assert old["events"].tolist() == [1,0]
    assert old["peak_n"].tolist() == [20.,.5]
    assert old["first_force_n"][0] == 12.
    assert old["first_body"][0] == 8 and old["first_toy"][0] == 1
    assert old["first_time_s"][0] == pytest.approx(.006)
    assert old["contact_s"][0] == pytest.approx(.004)
    assert old["collision"].tolist() == [True,False]
    # Six quiet samples + two before first hit <10, remains same event.
    second = cycle(env, s, forces=f)
    assert second["events"].tolist() == [1,0]
    cycle(env, s)
    last = cycle(env, s, forces=f)
    assert last["events"].tolist() == [2,0]
    assert env.last is last
    env.reset(torch.tensor([0]))
    assert old["events"].tolist() == [1,0] and last["events"].tolist() == [2,0]
    assert env.totals["events"][0] == 0
    assert env.ticks.tolist() == [0,4]
    stats = env.profiler.flush()
    for phase in ("candidate", "force", "plan", "observe", "contact", "reward"):
        assert stats[phase+"_ms"] > 0
    assert env.profiler.flush() == {}


def test_one_substep_over_threshold_aborts():
    toys = torch.tensor([[[1.,0.,.04,.04,.04,1.]]]).repeat(2,1,1)
    env = Runtime(2, "cpu", toys, strict=True)
    s = standing()
    f = torch.zeros(2,10,17,1)
    f[0,9,16] = .501
    x = cycle(env,s,forces=f)
    assert x["fail"].tolist() == [True,False]
    assert x["first_time_s"][0] == pytest.approx(.020)
    env.begin(torch.zeros_like(env.previous))
    with pytest.raises(RuntimeError):
        env.finish(s)


def test_batched_debounce_matches_per_sample_counting():
    toys = torch.tensor([1.,0.,.04,.04,.04,1.]).expand(5,3,6)
    env = Runtime(5, "cpu", toys, strict=False, speed=0.)
    g = torch.Generator().manual_seed(415)
    quiet = torch.full((5,3),10)
    count = torch.zeros(5,dtype=torch.long)
    duration = torch.zeros(5)
    for _ in range(8):
        force = (torch.rand(5,10,17,3,generator=g) > .994).float()
        for sample in force.unbind(1):
            hit = sample.amax(1) > .5
            count += (hit & (quiet >= 10)).sum(-1)
            quiet = (quiet + 1).masked_fill(hit,0)
            duration += .002 * hit.any(-1)
        info = cycle(env,standing(5),forces=force)
        assert torch.equal(info["events"],count)
        assert torch.allclose(info["contact_s"],duration)
        assert torch.equal(env.quiet,quiet.clamp_max(10))
        assert not info["fail"].any() and not info["valid"].any()


def test_continue_on_contact_strike_cannot_earn_landing_reward():
    toys = torch.tensor([1.,0.,.04,.04,.04,1.]).expand(2,1,6)
    env = Runtime(2,"cpu",toys,strict=False)
    s = standing()
    cycle(env,s)
    f = torch.zeros(2,10,17,1)
    f[0,9,0,0] = 2.  # foot hits a toy before floor contact
    f[1,9,4,0] = 2.  # trunk hits a toy in the same swing
    strike = cycle(env,s,flight=True,land_at=10,forces=f)
    assert strike["missed"][:,0].tolist() == [True,False]
    assert not strike["fail"].any()
    cycle(env,s,flight=True,land_at=10)
    info = cycle(env,s)
    assert info["touchdown"][:,0].tolist() == [False,True]
    assert not info["touchdown_score"].any() and info["safe"][1,0]
    expected = sum(info[key] * weight for key, weight in CONFIG["weights"].items())
    assert torch.allclose(info["reward"],expected)


def test_blocked_target_and_terminal_priority():
    toys = torch.zeros(2,1,6)
    toys[0,0] = torch.tensor([0.,0.,1.,1.,.07,1.])
    env = Runtime(2,"cpu",toys)
    s = standing()
    first = cycle(env,s)
    assert first["blocked"].tolist() == [True,False]
    assert first["fail"].tolist() == [True,False]
    assert not first["touchdown_score"].any()
    env.reset(torch.tensor([0]))
    s["base"][:,0] = 3.13
    s["base"][0,2] = .15
    s["feet"][...,0] += 3.13
    s["rom"][:,0] = 3.13
    final = cycle(env,s)
    assert final["goal"].tolist() == [False,True]
    assert final["fall"].tolist() == [True,False]
    assert torch.isfinite(final["reward"]).all()


def test_local_height_uses_heading_and_conservative_footprint():
    toys = torch.tensor([[[.08,.0,.004,.004,.03,1.]],[[.0,.079,.002,.002,.05,2.]]])
    grid = torch.tensor([[.08,0.,0.],[-.08,0.,0.]])
    result = local_height(torch.zeros(2,3), torch.tensor([0.,torch.pi/2]), toys, grid)
    assert torch.allclose(result,torch.tensor([[.03,0.],[.05,0.]]))


def test_actual_first_contact_after_twenty_ms_and_no_double_score():
    env = Runtime(2, "cpu", torch.zeros(2,0,6))
    env.reset(torch.arange(2), phase=torch.tensor([0.,.5]))
    s = standing()
    info = cycle(env,s)
    assert not info["blocked"].any(), env.planner.reason
    assert env.planner.valid.tolist() == [[True,False,False,True],[False,True,True,False]]
    assert not cycle(env,s,flight=True,land_at=10)["touchdown"].any()
    assert not cycle(env,s,flight=True,land_at=10)["touchdown"].any()
    saved = env.planner.goal_w.clone()
    y = cycle(env,s,flight=True,land_at=4)
    assert y["touchdown"][0,0] and not y["touchdown"][1,0]
    assert y["touchdown_substep"][0,0] == 4
    assert torch.equal(saved, y["goal_w"])
    assert y["pressure_w"][0,0,0] == pytest.approx(.184)
    assert y["center_w"][0,0,0] == pytest.approx(.18)
    assert y["measured"][0,0] and y["error_m"][1,0].isnan()
    assert y["touchdown_score"][0] > 0.
    assert not cycle(env,s)["touchdown_score"].any()


def test_missing_pressure_never_reported_as_zero_error():
    env = Runtime(2, "cpu", torch.zeros(2,0,6))
    s = standing()
    cycle(env,s)
    for _ in range(2):
        cycle(env,s,flight=True,land_at=10)
    out = cycle(env,s,cop=False)
    assert out["touchdown"][:,0].all()
    assert not out["measured"].any()
    assert out["error_m"].isnan().all()
    assert out["center_error_m"][:,0].isfinite().all()


def test_rolling_velocity_and_clf_history():
    s = standing()
    s["geometry"]["hub_velocity"][...,0] = .21
    s["rom"][:,9:] = 3.
    contact = torch.ones(2,4,dtype=torch.bool)
    front, lateral, rolling = slip_costs(s,contact)
    assert not front.any() and not lateral.any() and rolling.max() < 1.e-6
    s["geometry"]["hub_velocity"][...,1] = .23
    _, lateral, rolling = slip_costs(s,contact)
    assert torch.allclose(lateral, torch.tensor([.23,.23]))
    assert rolling.max() < 1.e-6
    A = torch.tensor([[0.,1.],[-1.,-2.]])
    P = torch.tensor([[1.5,.5],[.5,.5]])
    assert torch.equal(A.T @ P + P @ A, -torch.eye(2))
    assert torch.all(torch.linalg.eigvalsh(P) > 0)
    assert energy(torch.ones(1,3), torch.zeros(1,3), 1.).item() == 2.25
    clf = CLF(2, "cpu")
    refs = (s["feet"].clone(), s["foot_vel"], s["rom"][:,:3], s["rom"][:,3:6])
    indices = contact.long()
    def update():
        return clf.step(s,refs,contact,indices,contact,~contact)["clf_violation"]
    assert not update().any()
    s["feet"][:,0,0] += .03
    assert (update() > 0.).all()
    indices[0,0] += 1
    violation = update()
    assert violation[0] == 0 and violation[1] > 0
    clf.reset(torch.tensor([1]))
    assert update()[1] == 0


def test_command_profile_changes_per_episode_and_per_lane():
    s = standing()
    env = Runtime(2, "cpu", torch.zeros(2,0,6))
    env.start_stop = True
    env.ticks[:] = torch.tensor([10, 30])
    torch.testing.assert_close(env.obs(s, "teacher")[:, 0], torch.tensor([.1, .2]))
    env.reset([0])
    env.ticks[1] = 205
    torch.testing.assert_close(env.obs(s, "A")[:, 0], torch.zeros(2))
    env.reset([0])
    env.ticks[1] = 250
    torch.testing.assert_close(env.obs(s, "B")[:, 0], torch.tensor([0., .2]))
