"""K-Map-Concat stores observed risk in its own delivery-aligned bank."""
import math

import pytest
import torch

from . import distill
from .map_history import MAP_WIDTH, SLOT_SIZE, TTL, read_history, update_history
from .packed import packed_replay
from .spatial_actor import install
from .sync_read import RECENT
from .test_foot_action_ablation import student
from .test_k_actor import _collect
from .test_k_memory import _observation


@torch.no_grad()
def test_delayed_map_read_warps_original_values_once_and_ignores_unseen_cells():
    history = torch.zeros(2, RECENT, SLOT_SIZE)
    weights = torch.zeros(2, RECENT)
    weights[:, -1] = 1.
    # Give unobserved cells the highest possible forecast. They must not
    # contribute evidence even when covered cells in the same tile do.
    prob = torch.ones(2, 32, 24)
    seen = torch.zeros_like(prob)
    seen[:, 12, 14:16] = 1.
    prob[:, 12, 14:16] = torch.tensor([.2, .75])
    ids = torch.tensor([0])
    history = update_history(history, torch.zeros(2, 3), prob, seen, ids)
    snapshot = history[..., :MAP_WIDTH].clone()

    def check(x, y):
        risk, coverage = read_history(history, weights).float().view(2, 2, 16, 12).unbind(1)
        assert risk[0, x, y] == pytest.approx(.75, abs=.001)
        assert coverage[0, x, y] == pytest.approx(.5, abs=.001)
        assert not risk[1].any() and not coverage[1].any()
        assert not risk[coverage == 0.].any()
        assert torch.equal(history[..., :MAP_WIDTH], snapshot)

    check(6, 7)  # (0.16, 0.12) m
    for _ in range(8):
        step = torch.tensor([[.01, 0., 0.]]).expand(2, -1)
        history = update_history(history, step, prob, seen, ids[:0])
    check(5, 7)  # (0.08, 0.12) m
    turn = torch.tensor([[0., 0., math.pi]]).expand(2, -1)
    history = update_history(history, turn, prob, seen, ids[:0])
    check(3, 4)  # (-0.08, -0.12) m
    history[:, :, -1] = TTL + .01
    assert not read_history(history, weights).any()


@torch.no_grad()
def test_map_attention_separates_missing_coverage_from_safe_evidence():
    history = torch.zeros(1, RECENT, SLOT_SIZE)
    ones = torch.ones(1, 32, 24)
    step, ids = torch.zeros(1, 3), torch.tensor([0])
    for p, mask in ((.75, 1.), (.25, 1.), (1., 0.)):
        history = update_history(history, step, ones * p, ones * mask, ids)
    weights = torch.zeros(1, RECENT)
    weights[:, -3:] = torch.tensor([.25, .50, .25])
    risk, coverage = read_history(history, weights).float().view(2, 16, 12)
    torch.testing.assert_close(coverage, torch.full_like(coverage, .75), atol=.001, rtol=0.)
    expected = (.25 * .75 + .50 * .25) / .75
    torch.testing.assert_close(risk, torch.full_like(risk, expected), atol=.001, rtol=0.)


@torch.no_grad()
def test_live_coverage_cuts_off_expired_tiles_even_before_snapshot_ttl():
    history = torch.zeros(1, RECENT, SLOT_SIZE)
    seen = torch.ones(1, 32, 24)
    history = update_history(history, torch.zeros(1, 3), .75 * seen, seen, torch.tensor([0]))
    weights = torch.zeros(1, RECENT)
    weights[:, -1] = 1.
    # A single surviving fine cell keeps its own coarse tile observable.
    # All other tiles have lost support in the current, odometry-aligned crop.
    seen.zero_()
    seen[0, 7, 8] = 1.
    read = read_history(history, weights, current_seen=seen).view(2, 16, 12)
    assert torch.count_nonzero(read) == 2
    torch.testing.assert_close(read[:, 3, 4].float(), torch.tensor([.75, 1.]), atol=.001, rtol=0.)


@torch.no_grad()
def test_expired_live_grid_cannot_reappear_in_actor_or_collector(monkeypatch):
    model = install(student(), 3.2, inputs="map-concat")
    model.actor.module[0].weight[:, -32:].normal_(0., .1)
    obs = _observation()
    _, state, aux = model.act(**obs, state=model.initial(3))
    assert aux["map_read"].any()
    fresh = obs["fresh"]
    fresh.zero_()
    update = model.risk_field.update_grid

    def expire(*args, **kwargs):
        grid, anchor = update(*args, **kwargs)
        grid[:, 3].zero_()
        return grid, anchor

    monkeypatch.setattr(model.risk_field, "update_grid", expire)
    empty = state.clone()
    model._map_history(empty).zero_()
    expected = model.act(**obs, state=empty)[0]
    mean, held, aux = model.act(**obs, state=state)
    assert model._map_history(held)[..., :MAP_WIDTH].any()
    assert not aux["map_read"].any()
    torch.testing.assert_close(mean, expected)
    actual, _, _ = model.sample_inplace(obs, state.clone(), fresh.nonzero(as_tuple=True)[0])
    assert not model.risk_field._last_map_read.any()
    torch.testing.assert_close(actual, expected, atol=5.e-6, rtol=1.e-4)


@torch.no_grad()
def test_map_storage_cannot_change_visual_cache_or_consume_limb_forecasts():
    model = install(student(), 3.2, inputs="map-concat")
    assert not model.replay_forecasts and model.risk_writer is None
    obs = _observation()
    initial = model.initial(3)
    model.window_probabilities(initial).fill_(float("nan"))
    model.actor.module[0].weight[:, -32:].normal_(0., .1)
    _, state, aux = model.act(**obs, state=initial)
    assert model._map_history(state).shape == (3, 8, 388)
    assert aux["map_read"].shape == (3, 384) and aux["map_read"].any()
    assert state.isfinite().all() and aux["map_read"].isfinite().all()
    # An old map may change actions despite no incoming frame. It cannot
    # change the FMN keys, features or the current limb prediction.
    obs["fresh"].zero_()
    empty = state.clone()
    model._map_history(empty).zero_()
    a, left, old = model.act(**obs, state=empty)
    b, right, new = model.act(**obs, state=state)
    assert (a - b).abs().max() > 1.e-6
    assert not old["map_read"].any() and new["map_read"].any()
    assert torch.equal(model._split_action_state(left)[0], model._split_action_state(right)[0])
    assert torch.equal(old["risk_windows"], new["risk_windows"])
    args = distill.options(["--toy-root", ".", "--eval-student", "k.pt", "--eval-full-dr",
                            "--eval-mix-i-dr", "--mask-k-input", "memory"])
    distill._apply_spatial_options(model, args)
    masked, stored, _ = model.act(**obs, state=state)
    torch.testing.assert_close(masked, a)
    assert torch.equal(stored, right)


def test_wheel_mask_requires_a_wheel_actor_and_isolated_full_dr_eval():
    flags = ["--toy-root", ".", "--eval-student", "k.pt", "--mask-k-input", "wheel"]
    with pytest.raises(SystemExit):
        distill.options(flags)
    args = distill.options(flags + ["--eval-full-dr", "--eval-mix-i-dr"])
    with pytest.raises(ValueError, match="no wheel input"):
        distill._apply_spatial_options(install(student(), 3.2, inputs="map-concat"), args)


@torch.no_grad()
def test_wheel_mask_preserves_generic_coverage_and_recorded_history():
    torch.manual_seed(47)
    model = install(student(), 3.2, inputs="wheel-risk")
    model.actor.module[0].weight[:, -32:].normal_(0., .1)
    obs, initial = _observation(), model.initial(3)
    normal, state, aux = model.act(**obs, state=initial)
    batch, _, _ = _collect(model, initial)
    saved = batch["map_read"].clone()
    generic = saved.clone()
    generic.unflatten(-1, (4, -1))[..., 1:3, :].zero_()
    reference = packed_replay(model, initial, dict(batch, map_read=generic))["mean"]

    args = distill.options(["--toy-root", ".", "--eval-student", "k.pt", "--eval-full-dr",
                            "--eval-mix-i-dr", "--mask-k-input", "wheel"])
    distill._apply_spatial_options(model, args)
    assert args.wheel_assembly
    calls = []
    hook = model.spatial_actor.map_encoder.register_forward_pre_hook(lambda m, x: calls.append(x[0]))
    try:
        masked, stored, diagnostics = model.act(**obs, state=initial)
    finally:
        hook.remove()
    original = aux["map_read"].float().unflatten(-1, (4, -1))
    actual = calls[0].unflatten(-1, (4, -1))
    assert original.any(-1).any(0).all()
    assert torch.equal(actual[:, [0, 3]], original[:, [0, 3]])
    assert not actual[:, 1:3].any()
    assert torch.equal(stored, state) and torch.equal(aux["map_read"], diagnostics["map_read"])
    assert (normal - masked).abs().max() > 1.e-6
    torch.testing.assert_close(packed_replay(model, initial, batch)["mean"], reference)
    assert torch.equal(batch["map_read"], saved)

    args.mask_k_input = "memory"
    distill._apply_spatial_options(model, args)
    assert (model.act(**obs, state=initial)[0] - masked).abs().max() > 1.e-6


@torch.no_grad()
@pytest.mark.parametrize("mode", ["map-concat", "wheel-risk"])
def test_map_replay_uses_only_collected_read_and_clears_on_partial_reset(mode):
    model = install(student(), 3.2, inputs=mode)
    model.actor.module[0].weight[:, -32:].normal_(0., .1)
    _, initial, _ = model.act(**_observation(), state=model.initial(3))
    batch, expected, _ = _collect(model, initial)
    reads = batch.pop("map_read")
    assert not reads[3:6, 1].any() and reads[6, 1].any()
    with pytest.raises(ValueError, match="map_read"):
        packed_replay(model, initial, batch)
    with pytest.raises(ValueError, match="map_read"):
        packed_replay(model, initial, dict(batch, map_read=reads[..., :-1]))
    batch["map_read"] = reads
    # Replay restores the issued read even if the predictor has since moved.
    model.risk_field.out.bias.add_(20.)
    replay = packed_replay(model, initial, batch)
    torch.testing.assert_close(replay["mean"], expected, atol=5.e-6, rtol=1.e-4)
    reads[7, 0].zero_()
    changed = packed_replay(model, initial, batch)
    diff = (changed["mean"] - replay["mean"]).abs().amax(-1)
    assert (diff > 1.e-6).nonzero().tolist() == [[7, 0]]
