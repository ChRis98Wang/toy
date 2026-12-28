"""Isolate the channels used by the motor head without new rollouts."""
import pytest
import torch

from .distill_loss import _replay_inputs
from .k_motion_effect import _map_scores, action_effects
from .spatial_actor import install
from .test_foot_action_ablation import student
from .test_k_actor import _collect


@pytest.mark.parametrize("mode,channels", [
    ("full", ("time", "hard", "field")), ("lead-space", ("time", "hard", "field")),
    ("lite", ("time", "hard")), ("lead", ("time", "hard")), ("space", ("field",)),
    ("concat", ("history", "history_hard")), ("memory", ("writes",)),
    ("map-concat", ("map",)), ("wheel-risk", ("map", "wheel")), ("pure", ()),
])
@torch.no_grad()
def test_only_direct_channels_and_no_probe_side_effects(mode, channels):
    torch.manual_seed(19)
    model = install(student(), 3.2, mode, motion_k=True)
    if model.risk_writer is not None:
        model.risk_writer.weight.normal_(0., .01)
    b, issued, _ = _collect(model)
    inputs = _replay_inputs(model, b)
    old = {k: v.clone() for k, v in inputs.items()}
    valid = torch.ones_like(b["done"])
    valid[:, 2] = False
    peaks = torch.zeros(9, 3, 4)
    peaks[5, :, 2] = 80.  # lane 1 reset at tick 2, lane 2 excluded
    initial = model.initial(3)
    issued[:, 2] = torch.nan
    rng = torch.random.get_rng_state()
    metrics = action_effects(model, initial, inputs, valid, peaks, issued)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert model.spatial_actor.mask_input is None
    assert all(torch.equal(v, inputs[k]) for k, v in old.items())
    if mode == "pure":
        assert not metrics
        return
    assert metrics["action_probe_steps"] == 18
    assert metrics["action_probe_prehard_legs"] == 2
    assert metrics["action_probe_replay_max_rad"] < 1.e-5
    assert {k for k in metrics if k.endswith("_mae_rad")} == {f"action_{c}_mae_rad" for c in channels}
    for name in channels:
        assert metrics[f"action_{name}_mae_rad"] > 0.
        assert metrics[f"action_{name}_prehard_rad"] >= 0.
    empty = action_effects(model, initial, inputs, valid, peaks.zero_(), issued)
    assert empty["action_probe_prehard_legs"] == 0 and not any(k.endswith("_prehard_rad") for k in empty)
    assert not action_effects(model, initial, inputs, ~torch.ones_like(valid), peaks, issued)


@torch.no_grad()
def test_skill_scores_same_cells_ignoring_unknown_and_degenerate_targets():
    labels = torch.tensor([0., 1., float("nan")]).expand(1, 1, 3, 1, 3)
    seen = torch.tensor([True, True, False]).view(1, 1, 1, 3)
    logits = torch.zeros_like(labels)
    logits[:, :, 1:] = torch.tensor([-90., 90., 0.])
    scores = _map_scores(logits, labels, seen)
    assert scores == {"probe_map_cells": 2, "probe_map_skill": 0., "probe_wheel_cells": 4, "probe_wheel_skill": 1.}
    assert _map_scores(logits[:, :, 0], torch.ones_like(labels[:, :, 0]), seen) == {"probe_map_cells": 2}


def test_log_summary_keeps_runs_and_randomization_separate_and_skips_partial_tail(tmp_path, capsys):
    import json
    from tools.k_motion_readout import read, summary

    path = tmp_path / "metrics.jsonl"
    rows = [dict(iteration=i, k_inputs="full", toys=12, dr_physics_full_target=full,
                 action_probe_steps=64, action_hard_mae_rad=.003) for i, full in enumerate([1., .75, .75, 1.])]
    path.write_bytes(("".join(json.dumps(r) + "\n" for r in rows) + '{"iteration":').encode())
    groups = read(path, 3)
    assert [len(g) for g in groups.values()] == [2, 1]
    summary(next(iter(groups.values())))
    assert "3 / — / —" in capsys.readouterr().out


@torch.no_grad()
def test_wheel_and_map_preserve_visibility_and_do_not_attribute_coverage_to_risk():
    from .map_history import H, W
    model = install(student(), 3.2, "wheel-risk", motion_k=True)
    b, issued, _ = _collect(model)
    inputs = _replay_inputs(model, b)
    valid = torch.ones_like(b["done"])
    peaks = torch.zeros(*valid.shape, 4)
    inputs["map_read"].fill_(.5)
    weight = model.spatial_actor.map_encoder[0].weight
    weight[:, :3*H*W] = 0.  # policy sees only coverage
    metrics = action_effects(model, model.initial(3), inputs, valid, peaks, issued)
    assert metrics["action_map_mae_rad"] == metrics["action_wheel_mae_rad"] == 0.
    weight[:, H*W:3*H*W] = .02
    metrics = action_effects(model, model.initial(3), inputs, valid, peaks, issued)
    assert metrics["action_map_mae_rad"] == 0. < metrics["action_wheel_mae_rad"]
