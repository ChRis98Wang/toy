"""Sensor -> safety -> detached FIFO -> transformer -> direct joint targets."""
import torch

from . import landing_bank
from .k_motion_effect import action_effects
from .landing_transformer import LandingTransformer
from .packed import packed_replay
from .spatial_actor import install
from .test_k_actor import _collect, student


def test_empty_slots_are_silent_and_old_maps_have_a_live_motor_gradient():
    torch.manual_seed(301)
    block = LandingTransformer(320)
    head = torch.randn(2, 320, requires_grad=True)
    sensors = torch.randn(2, 49)
    read = torch.full((2, 4, 8, 12), -1.)
    read[0, 0, -2:] = torch.rand(2, 12)
    read.requires_grad_()
    out = block(head, sensors, read.flatten(1))
    assert out.shape == (2, 4, 16) and out.isfinite().all()
    assert not out[1].count_nonzero() and not out[0, 1:].count_nonzero()
    change = read.detach().clone()
    change[0, 0, -2, 4] = 1.
    assert not torch.equal(out, block(head, sensors, change.flatten(1)))
    out.square().sum().backward()
    assert read.grad is None and head.grad.abs().sum() > 0
    assert not head.grad[1].count_nonzero()
    for p in (block.kv.weight, block.embed[0].weight, block.query.weight, block.ff[0].weight):
        assert p.grad.isfinite().all() and p.grad.abs().sum() > 0


def _student():
    model = student()
    model.risk_field.sole = True
    return install(model, 3.2, inputs="full", motion_k=True)


def test_online_fast_and_packed_match_and_issued_maps_are_constants():
    torch.manual_seed(415)
    model = _student()
    initial = model.initial(3)
    b, issued, _ = _collect(model, initial)
    assert b["map_read"].shape == (*issued.shape[:2], landing_bank.READ_WIDTH)
    out = packed_replay(model, initial, b)
    torch.testing.assert_close(out["mean"], issued, atol=1e-5, rtol=1e-4)
    # Simulate known sensor support around all four landing centres. Only
    # the value read from the OLD slot differs between the two histories.
    t, n = issued.shape[:2]
    fake = torch.rand(t, n, 4, 8, 12)
    b["map_read"] = fake.flatten(2).requires_grad_()
    out = packed_replay(model, initial, b)
    out["mean"].square().sum().backward()
    assert model.spatial_actor.landing_reader.kv.weight.grad.abs().sum() > 0
    assert b["map_read"].grad is None
    for module in (model.risk_field, model.future_risk):
        assert all(p.grad is None for p in module.parameters())
    stats = action_effects(model, initial, b, torch.ones_like(b["fresh"]),
                           torch.zeros(t, n, 4), out["mean"].detach())
    assert stats["action_map_history_mae_rad"] > 0 and stats["action_map_mae_rad"] > 0
    model.spatial_actor.mask_input = "memory"
    blocked = packed_replay(model, initial, b)["mean"]
    assert not torch.equal(blocked, out["mean"])
    alternate = dict(b, map_read=torch.full_like(b["map_read"], -1.))
    torch.testing.assert_close(blocked, packed_replay(model, initial, alternate)["mean"], atol=0., rtol=0.)


def test_full_safety_signal_changes_control_through_bank_only():
    torch.manual_seed(421)
    model = _student().eval()
    field = model.risk_field
    # Keep raw ToF evidence, odometry and all other features identical.
    # A controlled observed raster lets us intervene on the prediction alone.
    update = field.update_grid
    def observed(*args, **kwargs):
        grid, h = update(*args, **kwargs)
        grid[:, 3] = 1.
        return grid, h
    field.update_grid = observed
    def predict(bias):
        with torch.no_grad():
            field.out.weight.zero_()
            field.out.bias.fill_(bias)
        b, issued, time = _collect(model)
        return b["map_read"], issued, time
    low, x, tx = predict(-3.)
    high, y, ty = predict(3.)
    assert not torch.equal(low, high) and not torch.equal(x, y)
    torch.testing.assert_close(tx, ty)
    model.spatial_actor.mask_input = "memory"
    torch.testing.assert_close(predict(-3.)[1], predict(3.)[1], atol=0., rtol=0.)
