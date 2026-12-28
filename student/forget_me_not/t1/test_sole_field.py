"""Sparse, pre-action, sole-on-toy supervision without a simulator."""
import math

import pytest
import torch

from .risk_field import CELLS, H, W, X_MIN, X_MAX, Y_MIN, Y_MAX, grid_centres
from .sole_field import SoleEvaluator, pack_sole_labels, sole_eval, sole_sums


def _example(steps=5, lanes=1):
    m = torch.zeros(steps, lanes, dtype=torch.bool)
    v = torch.zeros(steps, lanes, 4)
    pose = v.clone()
    pose[..., 2] = 1.
    xy = grid_centres("cpu")[11, 13].expand(steps, lanes, 4, 2).clone()
    return dict(valid=~m, takeover=m.clone(), fresh=m.clone(), done=m.clone(),
                sole_toy_peak_n=v.clone(), sole_surface_peak_n=v.clone(), sole_xy=xy), pose


def test_pre_action_time_and_rotated_world_location_use_lane_local_frame_order():
    batch, pose = _example(5, 2)
    batch["fresh"][[0, 1, 3], 0] = True
    batch["fresh"][[0, 2, 4], 1] = True
    batch["valid"][0, 0] = False  # invalid arrival still consumes a frame slot
    pose[1, 0] = torch.tensor([2., 4., 0., .6])
    pose[2, 0, :2] = 7.  # not the frame used by lane 0
    x, y = grid_centres("cpu")[17, 7]
    batch["sole_xy"][2, 0, 2] = torch.stack((2. - y, 4. + x))
    batch["sole_surface_peak_n"][2, :, 2] = 75.
    batch["sole_toy_peak_n"][2, 0, 2] = 1.
    # A toy strike at the terminal transition is an important positive.
    batch["done"][2, 0] = True
    labels = pack_sole_labels(batch, torch.cat((pose, torch.ones_like(pose)), dim=-1))
    assert labels["sole_field_index"][2, :, 2].tolist() == [CELLS + 17 * W + 7, CELLS + 11 * W + 13]
    assert int(labels["sole_field_weight"].count_nonzero()) == 2

    z = torch.zeros(3, 2, H, W, requires_grad=True)
    loss, stats = sole_sums(z, labels)
    assert stats["sole_field_count"] == 2
    loss.backward()
    assert z.grad[1, 0, 17, 7] < 0 < z.grad[1, 1, 11, 13]
    assert z.grad.count_nonzero() == 2
    # Deliberately corrupt held ticks and both future maps in evaluation.
    probs = torch.full((5, 2, H, W), torch.nan)
    probs[1, 0, 17, 7], probs[2, 1, 11, 13] = .75, .25
    report = sole_eval(probs, batch, pose, torch.isfinite(probs))
    assert report == dict(sole_field_aligned_count=2, sole_field_observed_coverage=1.,
                          sole_field_count=2, sole_field_actual=.5, sole_field_pred=.5,
                          sole_field_brier=.0625, sole_field_bss=.75)


def test_ground_housing_and_held_support_never_become_toy_positives():
    batch, pose = _example()
    batch["fresh"][0] = True
    batch["sole_surface_peak_n"][0, 0] = torch.tensor([0., .5, 3., 0.])
    batch["sole_surface_peak_n"][1:, 0] = torch.tensor([88., 1., 10., .5])
    batch["sole_toy_peak_n"][1, 0] = torch.tensor([.5, .501, 2., 0.])
    batch["sole_toy_peak_n"][2:, 0, 0] = 22.
    batch["leg_toy_peak_n"] = torch.full_like(batch["sole_toy_peak_n"], 99.)
    batch["wheel_assembly_peak_n"] = torch.full((5, 1, 2), 89.74)
    batch["sole_xy"].requires_grad_()
    pose.requires_grad_()
    labels = pack_sole_labels(batch, pose)
    assert not any(v.requires_grad for v in labels.values())
    assert labels["sole_field_target"].nonzero().tolist() == [[1, 0, 1]]
    assert labels["sole_field_weight"].nonzero().tolist() == [[1, 0, 0], [1, 0, 1]]
    # Two visits to one cell with conflicting labels retain both Bernoulli votes.
    z = torch.full((1, 1, H, W), math.log(3), requires_grad=True)
    loss, stats = sole_sums(z, labels)
    assert stats["sole_field_count"] == 2
    assert (loss.detach() / 5).item() == pytest.approx(-.5 * math.log(.75 * .25))
    assert (stats["sole_field_brier"] / 5).item() == pytest.approx((.25 ** 2 + .75 ** 2) / 2)
    assert (stats["sole_field_actual"] / 5).item() == .5
    assert (stats["sole_field_pred"] / 5).item() == pytest.approx(.75)
    (loss / 5).backward()
    assert z.grad[0, 0, 11, 13].item() == pytest.approx(.25)
    assert z.grad.count_nonzero() == 1
    assert pose.grad is None and batch["sole_xy"].grad is None


def test_controller_reset_invalid_gap_adjacent_samples_and_map_age():
    batch, pose = _example(12, 12)
    batch["fresh"][1] = True
    batch["sole_surface_peak_n"][10, :, 0] = 4.
    batch["fresh"][1, 1] = False
    batch["fresh"][0, 1] = True  # ten ticks old
    batch["fresh"][11, 1] = True  # future
    batch["done"][3, 2] = True
    batch["takeover"][3, 3] = True
    batch["valid"][3, 4] = False
    batch["fresh"][10, 5:10] = True
    batch["done"][9, 5] = True
    batch["takeover"][9, 6] = True
    batch["valid"][9, 7] = False
    batch["takeover"][10, 8] = True
    batch["valid"][10, 9] = False
    batch["fresh"][:, 10] = False
    batch["done"][5, 11] = True
    batch["fresh"][8, 11] = True  # new episode with new map
    labels = pack_sole_labels(batch, pose)
    assert labels["sole_field_weight"].nonzero().tolist() == [[10, 0, 0], [10, 11, 0]]


def test_cell_bounds_corrupt_peaks_and_unknown_heading_are_dropped():
    batch, pose = _example(2, 3)
    batch["fresh"][0] = True
    batch["sole_surface_peak_n"][1] = 2.
    batch["sole_xy"][1, 0] = torch.tensor([[X_MIN, Y_MIN], [X_MAX, 0.], [0., Y_MAX], [0., torch.nan]])
    batch["sole_toy_peak_n"][1, 1, 0] = torch.nan
    batch["sole_surface_peak_n"][1, 1, 1] = torch.inf
    batch["sole_surface_peak_n"][0, 1, 2] = torch.nan
    batch["sole_xy"][1, 1, 3, 0] = X_MIN - .01
    pose[0, 2, 2:] = 0.
    labels = pack_sole_labels(batch, pose)
    assert labels["sole_field_weight"].nonzero().tolist() == [[1, 0, 0]]
    assert labels["sole_field_index"][1, 0, 0] == 0


@pytest.mark.parametrize("steps", [1, 3])
def test_no_samples_give_zero_gradient_and_no_eval_score(steps):
    batch, pose = _example(steps)
    z = torch.full((1, 1, H, W), torch.nan, requires_grad=True)
    loss, stats = sole_sums(z, pack_sole_labels(batch, pose))
    assert stats["sole_field_count"] == 0 and loss.item() == 0.
    loss.backward()
    assert not z.grad.any()
    probs = z.expand(steps, -1, -1, -1)
    assert sole_eval(probs, batch, pose, torch.isfinite(probs)) == dict(
        sole_field_aligned_count=0, sole_field_count=0)


@pytest.mark.parametrize("toy", [0., 1.])
def test_constant_labels_have_no_defined_bss(toy):
    batch, pose = _example()
    batch["fresh"][0] = True
    batch["sole_surface_peak_n"][3] = 2.
    batch["sole_toy_peak_n"][3] = toy
    probs = torch.full((5, 1, H, W), .5)
    report = sole_eval(probs, batch, pose, torch.isfinite(probs))
    assert report == dict(sole_field_aligned_count=4, sole_field_observed_coverage=1.,
                          sole_field_count=4, sole_field_actual=toy,
                          sole_field_pred=.5, sole_field_brier=.25)


def test_weighting_is_invariant_to_lane_minibatch_splits():
    batch, pose = _example(4, 3)
    batch["fresh"][0] = True
    batch["sole_surface_peak_n"][1, 0] = 3.
    batch["sole_surface_peak_n"][2, 2, 0] = 1.
    batch["sole_toy_peak_n"][2, 2, 0] = 1.
    labels = pack_sole_labels(batch, pose)
    z = torch.randn(1, 3, H, W, requires_grad=True)
    full, stats = sole_sums(z, labels)
    parts = [sole_sums(z[:, i:i+1], {k: v[:, i:i+1] for k, v in labels.items()}) for i in range(3)]
    torch.testing.assert_close(full, sum(loss for loss, _ in parts))
    for k in stats:
        torch.testing.assert_close(stats[k], sum(metrics[k] for _, metrics in parts))


def test_unknown_is_distinct_from_safe_and_no_gradient_crosses_a_hole():
    from .risk_field import grid_centres, relief_features
    p = torch.zeros(1, H, W)
    seen = torch.zeros_like(p)
    seen[:, 4:7, 5] = 1.
    p[:, 6, 5] = .8
    p[:, 5, 6] = .9  # no observation
    c = grid_centres('cpu')
    q = torch.stack([c[5, 5], c[5, 6], c[6, 5], c[5, 5]+10])[None]
    features = relief_features(p.requires_grad_(), q, seen).view(4, 3)
    assert not features.requires_grad
    torch.testing.assert_close(features, torch.tensor([
        [0., .4, 0.], [-1., 0., 0.], [.8, 0., 0.], [-1., 0., 0.]]))


def _streaming(probs, batch, pose, seen):
    score = SoleEvaluator(batch["valid"][0])
    for t in range(len(probs)):
        data = {k: v[t] for k, v in batch.items()}
        row = dict(fresh=data["fresh"], takeover=data["takeover"], issued_field_prob=probs[t],
                   issued_field_obs=seen[t], issued_field_pose=pose[t])
        score.record(row, data, data["valid"], data["done"])
    return score


def test_streaming_matches_sparse_batch_across_resets_and_async_arrivals():
    g = torch.Generator().manual_seed(7)
    steps, lanes = 51, 10
    batch, pose = _example(steps, lanes)
    def rand(*more):
        return torch.rand(steps, lanes, *more, generator=g)
    batch.update(fresh=rand() < .25, valid=rand() > .07, done=rand() < .06, takeover=rand() < .08)
    surface = batch["sole_surface_peak_n"] = 7. * (rand(4) < .35)
    batch["sole_toy_peak_n"] = surface * (rand(4) < .23)
    batch["sole_xy"] = rand(4, 2) - .5
    pose = rand(4) - .5
    probs = rand(H, W).requires_grad_()
    seen = rand(H, W) > .3
    expected = sole_eval(probs, batch, pose, seen)
    assert expected["sole_field_aligned_count"] > expected["sole_field_count"] > 10
    score = _streaming(probs, batch, pose, seen)
    assert score.report() == pytest.approx(expected)
    # No history allocation or gradient reference, even with live inputs.
    assert score.prob.numel() == score.seen.numel() == lanes * H * W
    assert all(not x.requires_grad for x in vars(score).values())


def test_streaming_uses_only_visible_cells_at_source_time_and_preserves_terminal():
    batch, pose = _example(11, 3)
    batch["fresh"][0] = True
    batch["sole_surface_peak_n"][9, :, 0] = 45.
    batch["sole_surface_peak_n"][10, :, 1] = 32.  # stale
    batch["sole_toy_peak_n"][9, :, 0] = 10.
    batch["done"][9, 0] = True
    probs = torch.zeros(11, 3, H, W)
    probs[0, 0, 11, 13] = .75
    probs[0, 2, 11, 13] = torch.nan
    seen = torch.ones_like(probs, dtype=torch.bool)
    seen[0, 1, 11, 13] = False  # invisible at source, visible on held tick
    expected = dict(sole_field_aligned_count=3, sole_field_count=1,
                    sole_field_observed_coverage=1/3, sole_field_actual=1.,
                    sole_field_pred=.75, sole_field_brier=.0625)
    assert sole_eval(probs, batch, pose, seen) == expected
    assert _streaming(probs, batch, pose, seen).report() == expected
    seen.zero_()
    assert _streaming(probs, batch, pose, seen).report() == dict(
        sole_field_aligned_count=3, sole_field_count=0, sole_field_observed_coverage=0.)
