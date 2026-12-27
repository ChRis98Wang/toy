"""Causality and isolation of the one-step delayed FMN forecast write."""
import pytest
import torch

from . import distill, test_distill_d_replay as fixture
from .packed import packed_replay
from .spatial_actor import install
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
def test_replay_uses_only_matching_arrivals_and_cannot_read_future_or_padding():
    torch.manual_seed(508)
    model = install(student(), 3.2, inputs="memory")
    model.risk_writer.weight.normal_(0., .1)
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
    assert result["risk_write_count"] == batch["fresh"].sum() == 8
    assert result["risk_write_power"].isfinite() and result["risk_write_power"] > 0.
    torch.testing.assert_close(result["mean"], expected, atol=5e-6, rtol=1e-4)
    prior[2, 0].fill_(.99)  # Lane 0's last delivery occurs at tick 7.
    changed = packed_replay(model, initial, batch)["mean"]
    torch.testing.assert_close(changed[:7], result["mean"][:7])
    torch.testing.assert_close(changed[:, 1:], result["mean"][:, 1:])
    assert (changed[7, 0] - result["mean"][7, 0]).abs().max() > 1e-6


def test_memory_mask_requires_full_student_evaluation():
    for flags in ([], ["--eval-full-dr"]):
        with pytest.raises(SystemExit):
            distill.options(["--toy-root", ".", "--eval-student", "k.pt",
                             "--mask-k-input", "memory", *flags])
