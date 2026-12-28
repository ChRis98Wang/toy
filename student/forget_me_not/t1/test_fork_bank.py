"""Parallel sole/limb toy maps are supervised measurements, never control labels."""
import pytest
import torch

from . import landing_bank as bank
from .k_motion_effect import action_effects
from .packed import packed_replay
from .risk_field import H, W, grid_centres
from .sole_field import SoleEvaluator
from .spatial_actor import install
from . import test_distill_d_replay as fixture
from .test_k_actor import _collect, student


def _model():
    model = student()
    model.risk_field.sole = True
    model.risk_field.enable_parallel_footholds()
    return install(model, 3.2, inputs="full", motion_k=True)


def test_opt_in_preserves_shared_head_and_detaches_inputs():
    field = student().risk_field
    with pytest.raises(ValueError):
        field.enable_parallel_footholds()
    field.sole = True
    grid = torch.randn(2, 3, 4, H, W, requires_grad=True)
    mem = torch.randn(2, 3, field.film.in_features, requires_grad=True)
    before = field(grid, mem).detach()
    rng = torch.get_rng_state()
    field.enable_parallel_footholds()
    assert torch.equal(rng, torch.get_rng_state())
    assert field.parallel_footholds
    with pytest.raises(ValueError):
        field.enable_parallel_footholds()
    logits = field(grid, mem)
    assert logits.shape == (2, 3, 5, H, W)
    torch.testing.assert_close(logits[:, :, 0], before)
    logits.mean().backward()
    assert mem.grad is grid.grad is None
    assert (field.out.weight.grad.flatten(1).abs().sum(1) > 0.).all()
    assert field.conv1.weight.grad.abs().sum() > 0.


def test_same_seed_keeps_the_original_controller_and_single_plane_columns():
    torch.manual_seed(7)
    base = student()
    base.risk_field.sole = True
    old = install(base, 3.2, inputs="full", motion_k=True).state_dict()
    torch.manual_seed(7)
    new = _model().state_dict()
    for key, expected in old.items():
        actual = new[key]
        if key.startswith("risk_field.out."):
            actual = actual[:1]
        elif key == "spatial_actor.landing_reader.embed.0.weight":
            actual = torch.cat((actual[:, :9], actual[:, 18:27], actual[:, -3:]), 1)
        assert torch.equal(actual, expected), key


@torch.no_grad()
def test_eval_and_play_keep_sole_telemetry_separate_from_limb_logits():
    model = _model().eval()
    sample = fixture.FootMemoryReplayTest()
    sample.setUp()
    obs = {k: v[0] for k, v in sample.batch.items() if k != "done"}
    field = model.risk_field
    field.out.weight.zero_()
    field.out.bias.fill_(3.)
    field.out.bias[0] = 0.
    _, state, aux = model.act(**obs, state=model.initial(3))
    prob, seen = model.risk_field_map(state)
    assert prob.shape == (3, H, W) and (prob == .5).all()
    assert torch.equal(prob, aux["risk_field_prob"])
    safe, known = model.foothold_safety_map(state)
    assert torch.equal(known, seen) and (safe[known] == .5).all()
    valid = torch.ones(3, dtype=torch.bool)
    scorer = SoleEvaluator(valid)
    row = dict(fresh=valid, issued_field_prob=prob, issued_field_obs=seen,
               issued_field_pose=torch.tensor([[0., 0., 1., 0.]]).expand(3, 4))
    info = dict(sole_xy=torch.zeros(3, 4, 2), sole_toy_peak_n=torch.zeros(3, 4),
                sole_surface_peak_n=torch.zeros(3, 4))
    scorer.record(row, info, valid, ~valid)
    assert torch.equal(scorer.prob, prob) and torch.equal(scorer.seen, seen)


def test_aligned_patch_order_reset_holds_and_missing_values():
    history = torch.zeros(3, bank.RECENT, bank.PARALLEL_SLOT, requires_grad=True)
    assert bank.RECENT * bank.PARALLEL_SLOT == 30752
    p = torch.zeros(3, 5, H, W)
    pattern = torch.arange(45).view(5, 3, 3) / 64.
    p[:, :, 14:17, 10:13] = pattern
    p[0, 3, 15, 11] = float("nan")
    seen = torch.ones(3, H, W)
    seen[0, 15, 12] = 0.
    step = torch.zeros(3, 3, requires_grad=True)
    xy = grid_centres("cpu")[15, 11].expand(3, 4, 2)
    ids = torch.arange(3)
    state = bank.update(history, step, p.requires_grad_(), seen, ids)
    assert not state.requires_grad
    state[2].zero_()
    old = state[0, -1, :-4].clone()
    # Only lane 1 receives another image. Lane 0's two patches must stay
    # aligned as the sensor moves and lane 2 must never see pre-reset maps.
    step = torch.tensor([[.04, 0., 0.], [0., 0., 0.], [0., 0., 0.]])
    bank.update(state, step, torch.zeros_like(p), seen, ids[1:2], inplace=True)
    assert torch.equal(old, state[0, -1, :-4])
    tokens = bank.read(state, xy - step[:, None, :2], torch.ones_like(seen))
    assert not tokens.requires_grad and tokens.shape == (3, 672)
    tokens = tokens.float().view(3, 4, 8, 21)
    assert (tokens[2] == -1.).all() and (tokens[0, :, :-1] == -1.).all()
    assert (tokens[1, :, -1, :18] == 1.).all()
    expected = 1. - pattern.flatten(1)
    torch.testing.assert_close(tokens[1, :, -2, :9], expected[0].expand(4, 9))
    torch.testing.assert_close(tokens[1, :, -2, 9:18], expected[1:])
    expected[:, 5] = -1.
    expected[3, 4] = -1.
    torch.testing.assert_close(tokens[0, :, -1, :9], expected[0].expand(4, 9))
    torch.testing.assert_close(tokens[0, :, -1, 9:18], expected[1:])
    state[..., -1] = bank.TTL
    assert (bank.read(state, xy, seen) == -1.).all()


def test_packed_online_parity_and_bidirectional_gradient_firewall():
    torch.manual_seed(515)
    model = _model()
    initial = model.initial(3)
    b, issued, windows = _collect(model, initial)
    assert b["map_read"].shape == (*issued.shape[:2], bank.PARALLEL_READ_WIDTH)
    # Deliberately poison supervision and confirm replay does not consume it.
    b["teacher"] = torch.full_like(issued, float("nan"))
    b["field_target_frames"] = torch.full_like(b["field_grid_frames"], float("nan"))
    out = packed_replay(model, initial, b)
    assert out["field_logits"].shape[-3:] == (5, H, W)
    torch.testing.assert_close(out["mean"], issued, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out["risk_windows"], windows, atol=1e-5, rtol=1e-4)
    out["field_logits"].mean().backward()
    assert model.risk_field.out.bias.grad.abs().min() > 0.
    assert not any(p.grad is not None for k, p in model.named_parameters()
                   if not k.startswith("risk_field."))
    model.zero_grad(set_to_none=True)
    # Simulate complete visibility to exercise both projections in each slot.
    b["map_read"] = torch.rand_like(b["map_read"]).requires_grad_()
    saved = b["map_read"].detach().clone()
    out = packed_replay(model, initial, b)
    out["mean"].square().sum().backward()
    assert b["map_read"].grad is None
    reader = model.spatial_actor.landing_reader
    grad = reader.embed[0].weight.grad
    assert grad.shape == (32, 39) and grad[:, :9].abs().sum() and grad[:, 9:18].abs().sum()
    assert reader.query.weight.grad.abs().sum() and reader.kv.weight.grad.abs().sum()
    for part in (model.risk_field, model.future_risk):
        assert all(p.grad is None for p in part.parameters())
    stats = action_effects(model, initial, b, torch.ones_like(b["fresh"]),
                           torch.zeros(*issued.shape[:2], 4), out["mean"].detach())
    for key in ("map_sole", "map_limb", "map", "map_history"):
        assert stats[f"action_{key}_mae_rad"] > 0.
    assert torch.equal(b["map_read"], saved)


@torch.no_grad()
def test_limb_changes_actions_only_through_landing_reader():
    torch.manual_seed(521)
    model = _model().eval()
    field = model.risk_field
    original = field.update_grid

    def observed(*args, **kwargs):
        grid, history = original(*args, **kwargs)
        grid[:, 3] = 1.
        return grid, history

    field.update_grid = observed
    field.out.weight.zero_()

    def predict(limb_bias):
        field.out.bias[1:].fill_(limb_bias)
        b, issued, windows = _collect(model)
        return b["map_read"].unflatten(-1, (4, 8, 21)), issued, windows

    low, a, w1 = predict(-3.)
    high, b, w2 = predict(3.)
    assert torch.equal(low[..., :9], high[..., :9])
    assert not torch.equal(low[..., 9:18], high[..., 9:18])
    assert torch.equal(w1, w2) and not torch.equal(a, b)
    model.spatial_actor.mask_input = "memory"
    assert torch.equal(predict(-3.)[1], predict(3.)[1])
