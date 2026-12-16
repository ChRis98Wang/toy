"""Unprivileged tests for the batched allocator and the 11-state integrator."""
import pytest
import torch

from planc_ppo.force_planner import (
    NO_SUPPORT, NUMERIC, SLIDE, TORQUE, UNREACHABLE, WRENCH, plan_forces,
)
from planc_ppo.rom import DAMPING, INERTIA, MASS, step


def scene(dtype=torch.float64, device="cpu"):
    # Three environments x three different world targets x three support nodes.
    x = torch.zeros(3, 11, device=device, dtype=dtype)
    x[:, 2] = .32
    x[:, 3] = x.new_tensor([0., .2, -.2])
    p = x.new_tensor([[.20, .166, 0.], [.20, -.166, 0.], [-.17, .14, 0.], [-.17, -.14, 0.]])
    p = p.expand(3, 3, 4, 3).clone()
    p[:, 1, 0, 1] -= .03
    p[:, 2, 0, 1] += .03
    active = torch.tensor([[0,1,1,0], [1,1,1,1], [1,0,0,1]], device=device, dtype=torch.bool)
    return x, p, active.expand(3, 3, 4).clone()


def test_static_and_independent_least_squares():
    x, p, active = scene()
    p = p[:1, :1].expand(1, 3, 4, 3)
    active = active[:1, :, None]
    r = plan_forces(x[:1], {}, p, active, limits={"static": True})
    assert r.feasible.tolist() == [[False, True, False]]
    assert (r.reason[0, [0, 2]] & WRENCH).all()
    f = r.forces[0, 1, 0]
    assert abs(f[:, 2].sum().item() - MASS * 9.81) < 1e-6
    assert r.residual[0, 1].abs().max() < 1e-6
    assert r.slip[0, 1].abs().max() < 1e-7


def test_candidate_forces_match_cpu_primal_and_change_after_touchdown():
    x, p, active = scene()
    params = {"dt": [.015, .02, .05]}
    reference = {"acc": x.new_tensor([[.1, .05, 0.], [-.05, 0., 0.], [.05, 0., .02]])}
    a = plan_forces(x, {}, p, active, reference, params)
    b = plan_forces(x, {}, p, active, reference, params, cpu_reference=True)
    torch.testing.assert_close(a.forces, b.forces, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(a.rom_state, b.rom_state, atol=1e-8, rtol=1e-8)
    assert a.feasible.all() and a.cost.isfinite().all()
    assert a.forces.shape == (3, 3, 3, 4, 3)
    assert a.rom_state.shape == (3, 3, 4, 11)
    assert a.forces[:, :, 0, 0].abs().max() == 0
    assert (a.forces[:, 1, 1:, 0, 2] - a.forces[:, 2, 1:, 0, 2]).abs().max() > 1.
    # Nonzero longitudinal speed makes the first loaded wheel resist motion.
    assert a.forces[1, 0, 0, 2, 0] < 0 < a.forces[2, 0, 0, 2, 0]
    assert a.slip.abs().max() < .01
    assert not torch.equal(a.rom_state[1, 1, -1], a.rom_state[1, 2, -1])
    # Compare the vectorized trajectory with explicit, causal steps.
    axis = x.new_tensor([0., 1., 0.]).expand(3, 3, 2, 3)
    prev = a.rom_state[:, :, 0]
    for h, dt in enumerate(params["dt"]):
        points = a.points[:, :, h]
        hubs = points[..., 2:, :] + x.new_tensor([0., 0., .07])
        prev = step(prev, a.forces[:, :, h], points, hubs, axis, dt=dt)
        torch.testing.assert_close(prev, a.rom_state[:, :, h + 1], atol=1e-9, rtol=1e-9)


def test_failures_mask_and_constraint_checks():
    x, p, active = scene()
    mask = active[:, None].expand(3, 3, 3, 4).clone()
    mask[0, 0, 1] = False
    reachable = torch.ones((3, 3), dtype=torch.bool)
    reachable[0, 1] = False
    jac = torch.eye(3, dtype=x.dtype)[None, None].repeat(3, 4, 1, 1) * .2
    bias = x.new_zeros((3, 4, 3))
    bias[2, :, 0] = 100.
    hub_velocity = x.new_zeros((3, 2, 3))
    hub_velocity[1, :, 1] = .34
    g = dict(reachable=reachable, jacobian=jac, bias=bias, hub_velocity=hub_velocity)
    r = plan_forces(x, g, p, mask, limits=dict(mu=.18))
    assert r.reason[0, 0] & NO_SUPPORT
    assert r.reason[0, 1] & UNREACHABLE
    assert (r.reason[1] & SLIDE).all()
    assert (r.reason[2] & TORQUE).all()
    assert r.cost[~r.feasible].isinf().all()
    assert (r.forces[..., 2] >= 0).all()
    assert (r.forces[..., :2].norm(dim=-1) <= .18 * r.forces[..., 2] + 1e-8).all()
    assert not r.forces[~mask].any()
    assert r.torque[r.feasible].abs().max() <= 32 + 1e-5
    # Wrong axle geometry must fail rather than imply no-slip.
    rp = plan_forces(x, dict(axle=x.new_tensor([0., 0., 1.])), p, mask)
    assert (rp.reason & NUMERIC).all()


def test_implicit_wheel_decay_and_free_couple():
    x, p, _ = scene()
    x[:, 9:] = x.new_tensor([10., -4.])
    axis = x.new_tensor([0., 1., 0.]).expand(3, 2, 3)
    p = p[:, 0]
    hub = p[:, 2:] + x.new_tensor([0., 0., .07])
    dt = .020
    free = torch.zeros_like(p)
    free[:, 0, 1] = 2.
    acc = x.new_tensor([0.4, -0.3]).expand(3, 2)
    result = step(x, torch.zeros_like(p), p, hub, axis, free, acc, dt=dt)
    J = x.new_tensor(INERTIA)
    torch.testing.assert_close(result[:, 9:], J*(x[:, 9:] - dt*acc)/(J + DAMPING*dt))
    assert (result[:, 9:].abs() < x[:, 9:].abs()).all()
    # Internal damping changes wheel rates, not whole-body angular momentum.
    torch.testing.assert_close(result[:, 6:9], dt*free.sum(-2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA hardware")
def test_cuda_pair():
    opts = dict(limits={"dt": .02})
    x, p, active = scene(torch.float32)
    ref = plan_forces(x, {}, p, active, cpu_reference=True, **opts)
    out = plan_forces(x.cuda(), {}, p.cuda(), active.cuda(), **opts)
    torch.testing.assert_close(out.forces.cpu(), ref.forces, atol=.002, rtol=1e-4)
    torch.testing.assert_close(out.rom_state.cpu(), ref.rom_state, atol=.0005, rtol=1e-4)
    assert torch.equal(out.reason.cpu(), ref.reason)
