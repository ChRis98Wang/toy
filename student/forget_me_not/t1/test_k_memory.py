"""Causality and isolation of delayed forecast writes and side reads."""
from copy import deepcopy

import pytest
import torch

from . import distill, test_distill_d_replay as fixture
from .packed import packed_replay
from .spatial_actor import install
from .sync_read import RECENT
from .test_foot_action_ablation import student
from .test_k_actor import _collect


@torch.no_grad()
def test_previous_forecast_changes_only_fresh_lanes_and_survives_as_memory():
    seed = fixture.FootMemoryReplayTest()
    seed.setUp()
    obs = {k: v[0] for k, v in seed.batch.items() if k != "done"}
    model = install(student(), 3.2, inputs="memory")
    assert not model.risk_writer.weight.any() and model.risk_writer.bias is None
    model.risk_writer.weight.normal_(0., .1)
    _, state, _ = model.act(**obs, state=model.initial(3))
    low = state.clone()
    model.window_probabilities(low).zero_()
    high = low.clone()
    model.window_probabilities(high)[:2].fill_(.7)
    obs["fresh"] = torch.tensor([True, False, True])
    a, left, _ = model.act(**obs, state=low)
    b, right, _ = model.act(**obs, state=high)
    # Lane 0 writes, lane 1 has no delivery, lane 2 sees the same prior.
    torch.testing.assert_close(a[1:], b[1:])
    torch.testing.assert_close(left[1:], right[1:])
    assert (a[0] - b[0]).abs().max() > 1e-6
    end = model.actor.cache_state_dim - model.actor.memory_length
    assert not torch.equal(left[0, :end], right[0, :end])

    args = distill.options(["--toy-root", ".", "--eval-student", "k.pt", "--eval-full-dr",
                            "--eval-mix-i-dr", "--mask-k-input", "memory"])
    distill._apply_spatial_options(model, args)
    masked, stored, _ = model.act(**obs, state=high)
    torch.testing.assert_close(masked, a)
    torch.testing.assert_close(stored, left)
    assert model.window_probabilities(stored).any()
    # Turning off new writes cannot erase a risk already embedded in FMN.
    obs["fresh"] = torch.zeros(3, dtype=torch.bool)
    held_a = model.act(**obs, state=left)[0]
    held_b = model.act(**obs, state=right)[0]
    assert (held_a[0] - held_b[0]).abs().max() > 1e-6
    # Even after a new identical token, older cached keys/values can
    # influence the action. Remove everything except the cache difference.
    cache_only = left.clone()
    cache_only[:, :end] = right[:, :end]
    obs["fresh"].fill_(True)
    fresh_a = model.act(**obs, state=left)[0]
    fresh_b = model.act(**obs, state=cache_only)[0]
    assert (fresh_a[0] - fresh_b[0]).abs().max() > 1e-6
    left[0].zero_()
    cache_only[0].zero_()
    torch.testing.assert_close(model.act(**obs, state=left)[0], model.act(**obs, state=cache_only)[0])
    with pytest.raises(ValueError, match="no memory input"):
        distill._apply_spatial_options(install(student(), 3.2, inputs="pure"), args)


@torch.no_grad()
@pytest.mark.parametrize("mode", ["memory", "concat"])
def test_replay_uses_only_matching_arrivals_and_cannot_read_future_or_padding(mode):
    torch.manual_seed(508)
    model = install(student(), 3.2, inputs=mode)
    if mode == "memory":
        model.risk_writer.weight.normal_(0., .1)
    else:
        model.actor.module[0].weight[:, -32:].normal_(0., .1)
    batch, expected, forecasts = _collect(model)
    initial = model.initial(3)
    prior = batch.pop("risk_write_frames")
    with pytest.raises(ValueError, match="risk_write_frames"):
        packed_replay(model, initial, batch)
    batch["risk_write_frames"] = prior[..., :-1]
    with pytest.raises(ValueError, match="risk_write_frames"):
        packed_replay(model, initial, batch)
    batch["risk_write_frames"] = prior
    assert not prior[0].any()
    torch.testing.assert_close(prior[1, 0], forecasts[2, 0].flatten())
    torch.testing.assert_close(prior[1, 1], forecasts[5, 1].flatten())
    prior[2, 1] = float("nan")  # Only two fresh frames for lane 1.
    result = packed_replay(model, initial, batch)
    if mode == "memory":
        assert result["risk_write_count"] == batch["fresh"].sum() == 8
        assert result["risk_write_power"].isfinite() and result["risk_write_power"] > 0.
    torch.testing.assert_close(result["mean"], expected, atol=5e-6, rtol=1e-4)
    prior[2, 0].fill_(.99)  # Lane 0's last delivery occurs at tick 7.
    changed = packed_replay(model, initial, batch)["mean"]
    torch.testing.assert_close(changed[:7], result["mean"][:7])
    torch.testing.assert_close(changed[:, 1:], result["mean"][:, 1:])
    assert (changed[7, 0] - result["mean"][7, 0]).abs().max() > 1e-6


def _observation():
    seed = fixture.FootMemoryReplayTest()
    seed.setUp()
    return {k: v[0] for k, v in seed.batch.items() if k != "done"}


@torch.no_grad()
def test_concat_uses_visual_attention_not_an_unweighted_pool():
    model = install(student(), 3.2, inputs="concat")
    reader = model.sync_reader
    # Set the first key coordinate to 5*x and make the only nonzero
    # query coordinate cancel the attention temperature.
    for p in reader.parameters():
        p.zero_()
    reader.query.bias[0] = reader.query.out_features ** .5
    reader.position.weight[0, 0] = 1.
    pose = torch.zeros(2, RECENT, 3)
    pose[0, -1, 0] = .2
    valid = torch.zeros(2, RECENT, dtype=torch.bool)
    valid[0, -2:] = True
    prior = torch.full((2, RECENT, 32), float("nan"))
    prior[0, -2] = 0.
    prior[0, -1] = 1.
    _, risk = reader(torch.zeros(2, model.actor.memory_dim), torch.zeros(2, 49),
                     torch.zeros(2), torch.zeros(2, RECENT, model.actor.d_model), pose, valid, prior)
    torch.testing.assert_close(risk[0], torch.ones(32).sigmoid())
    assert not risk[1].any()


@torch.no_grad()
def test_concat_preserves_pure_cache_and_can_remove_stored_risk_at_read_time():
    obs = _observation()
    base = student()
    pure = install(deepcopy(base), 3.2, inputs="pure")
    model = install(base, 3.2, inputs="concat")
    assert model.risk_writer is None and RECENT == 8
    reference, clean, _ = pure.act(**obs, state=pure.initial(3))
    first, state, _ = model.act(**obs, state=model.initial(3))
    torch.testing.assert_close(first, reference)
    assert torch.equal(model._split_action_state(state)[0], pure._split_action_state(clean)[0])
    assert not model._risk_history(state).any()
    low = state.clone()
    model.window_probabilities(low).zero_()
    high = low.clone()
    model.window_probabilities(high)[:2].fill_(.7)
    obs["fresh"] = torch.tensor([True, False, True])
    model.actor.module[0].weight[:, -32:].normal_(0., .1)
    a, left, aux_a = model.act(**obs, state=low)
    b, right, aux_b = model.act(**obs, state=high)
    assert (a[0] - b[0]).abs().max() > 1.e-6
    torch.testing.assert_close(a[1:], b[1:])
    for s in (left, right):
        assert model._risk_history(s).shape == (3, 8, 32)
    assert not model._risk_history(left).any()
    assert not model._risk_history(right)[1:].any()
    assert model._risk_history(right)[0, -1].eq(.7).all()
    # Equal sensors imply identical transformer cache and current forecasts.
    assert torch.equal(model._split_action_state(left)[0], model._split_action_state(right)[0])
    assert torch.equal(aux_a["risk_windows"], aux_b["risk_windows"])
    obs["fresh"].zero_()
    held, baseline, _ = model.act(**obs, state=left)
    live, stored, _ = model.act(**obs, state=right)
    assert torch.equal(model._risk_history(stored), model._risk_history(right))
    assert (live[0] - held[0]).abs().max() > 1.e-6
    args = distill.options(["--toy-root", ".", "--eval-student", "k.pt", "--eval-full-dr",
                            "--eval-mix-i-dr", "--mask-k-input", "memory"])
    distill._apply_spatial_options(model, args)
    masked, untouched, _ = model.act(**obs, state=right)
    torch.testing.assert_close(masked, held)
    assert torch.equal(untouched, stored)
    assert not model._risk_history(baseline).any()


def test_concat_reads_aligned_fifo_across_rollout_boundary_without_attention_gradient():
    obs = _observation()
    model = install(student(), 3.2, inputs="concat")
    with torch.no_grad():
        state = model.initial(3)
        # Force uniform attention to make the expected side read exact.
        model.sync_reader.query.weight.zero_()
        model.sync_reader.query.bias.zero_()
        motor = model.actor.module[0]
        motor.weight[:, :-32].zero_()
        motor.weight[:, -32:].normal_(0., .1)
        reads = []
        hook = motor.register_forward_pre_hook(lambda m, args: reads.append(args[0][:, -32:].clone()))
        try:
            for i in range(1, RECENT + 2):
                model.window_probabilities(state).fill_(i / 10.)
                _, state, _ = model.act(**obs, state=state)
                recent = torch.arange(max(1, i - RECENT + 1), i + 1) / 10.
                torch.testing.assert_close(reads[-1], recent.mean().expand(3, 32))
            torch.testing.assert_close(model._risk_history(state), recent[None, :, None].expand(3, -1, 32))
        finally:
            hook.remove()
    batch, expected, _ = _collect(model, state)
    out = packed_replay(model, state, batch)
    torch.testing.assert_close(out["mean"], expected, atol=5.e-6, rtol=1.e-4)
    # Lane 1 resets after tick 2 and gets no image until tick 6.
    with torch.no_grad():
        no_side = state.new_zeros(3, motor.in_features)
        torch.testing.assert_close(expected[3:6, 1], model.actor.module(no_side))
    out["mean"].sum().backward()
    assert motor.weight.grad[:, -32:].abs().sum() > 0.
    for parameter in model.sync_reader.parameters():
        assert parameter.grad is None or not parameter.grad.any()


def test_memory_mask_requires_full_student_evaluation():
    for flags in ([], ["--eval-full-dr"]):
        with pytest.raises(SystemExit):
            distill.options(["--toy-root", ".", "--eval-student", "k.pt",
                             "--mask-k-input", "memory", *flags])
