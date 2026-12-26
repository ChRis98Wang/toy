"""Recurrent replay must preserve episode boundaries and both reflected views."""
import numpy as np
import pytest
import torch

from .distill_policy import JointStudent
from .packed import OdometryPlan, make_replay_plan, odometer_steps


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("schedule", ["none", "few", "staggered", "all", "random"])
def test_odometer_replay_and_gradients(device, schedule):
    torch.manual_seed(11)
    a = JointStudent(sync_read=True).actor.to(device).train()
    ticks, n = 24, 7
    done = np.zeros((ticks, n), dtype=bool)
    if schedule == "few":
        done[[0, 1, -1], 2] = True
    if schedule == "staggered":
        done[1:18:2, 2] = True
        done[8:14, 1:5] = True
        done[-1] = True
    if schedule == "all":
        done[:] = True
    if schedule == "random":
        done = np.random.default_rng(42).random(done.shape) < .35
    plan = make_replay_plan(done, device)
    if schedule in ("none", "few"):
        assert isinstance(plan, list)
    else:
        assert isinstance(plan, OdometryPlan)
        assert plan.sizes.sum().item() == 2 * ticks * n
        assert plan.sizes.device.type == "cpu"
    flags = torch.from_numpy(done).to(device)
    p = torch.randn(n, ticks, 44, device=device).transpose(0, 1).requires_grad_()
    h = torch.randn(n, a.odometer_side_state_dim, device=device)
    h[:, -1] = torch.arange(n, device=device) % 2
    h.requires_grad_()
    variables = (p, h, *(v for name, v in a.named_parameters() if name.startswith("odo_")))
    reference = odometer_steps(a, p, h, flags)
    actual = odometer_steps(a, p, h, flags, plan)
    torch.testing.assert_close(actual, reference, atol=3e-6, rtol=3e-5)
    weight = torch.randn_like(actual)
    for x, y in zip(torch.autograd.grad(actual, variables, weight),
                    torch.autograd.grad(reference, variables, weight)):
        torch.testing.assert_close(x, y, atol=2e-5, rtol=3e-4)


def test_probe_has_no_training_side_effects(monkeypatch):
    from . import distill_speed

    actor = JointStudent(sync_read=True).actor.train()
    prior = torch.random.get_rng_state()
    first = actor.odo_gru_input.weight
    first.grad = torch.ones_like(first)
    state = first.detach().clone()
    use_packed, results = distill_speed.benchmark_odometry(actor, 16, 8)
    assert results["odometry_probe_match"] and isinstance(use_packed, bool)
    assert first.grad.eq(1.).all() and torch.equal(state, first)
    assert all(v.grad is None for v in actor.parameters() if v is not first)
    assert torch.equal(prior, torch.random.get_rng_state())
    monkeypatch.setattr(torch, "allclose", lambda *args, **kwargs: False)
    assert distill_speed.benchmark_odometry(actor, 16, 8) == (False, {"odometry_probe_match": False})
