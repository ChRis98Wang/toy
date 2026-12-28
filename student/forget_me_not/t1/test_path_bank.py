"""Sensor reads and measured sole landings agree at 20 mm resolution."""
import math

import pytest
import torch

from . import landing_bank as b
from .sole_field import _landing_cell, pack_sole_labels, sole_eval, sole_sums
from .test_sole_field import _example, _streaming


def _inputs(n):
    return (torch.zeros(n, b.RECENT, b.PATH_SLOT), torch.zeros(n, 3),
            torch.zeros(n, b.FINE_H, b.FINE_W), torch.ones(n, b.H, b.W), torch.arange(n))


def _read(h, centres, seen):
    flat, addresses, patch = b.read_candidates(h, centres, seen)
    assert flat.shape == (len(h), b.PATH_READ_WIDTH) and flat.dtype == torch.float16
    assert addresses.shape == (len(h), 4, 5) and addresses.dtype == torch.long
    assert patch.shape == (len(h), 4, 5, 25) and patch.dtype == torch.long
    assert torch.equal(addresses, patch[..., 12])
    assert not flat.requires_grad and b.PATH_READ_WIDTH == 160
    return flat.view(-1, 4, 5, 8).float(), addresses, patch


def test_exact_five_targets_for_all_1600_subcell_offsets():
    # 40 x 40 independent positions in one old 4 cm cell, sampled every mm.
    axis = (torch.arange(40) + .5) * .001
    xy = torch.cartesian_prod(axis, axis) + torch.tensor([.2, .12])
    offsets = torch.tensor([[0., 0.], [.045, 0.], [-.045, 0.], [0., .045], [0., -.045]])
    values = torch.arange(1, 6).float() / 8.
    for points in xy.split(80):
        n = len(points)
        goals = points[:, None] + offsets
        expected, inside = _landing_cell(goals, torch.tensor([0., 0., 1., 0.]).expand(n, 4), fine=True)
        assert inside.all()
        h, step, p, seen, lanes = _inputs(n)
        p.flatten(1).scatter_(1, expected, (1. - values).expand(n, 5))
        h = b.update(h, step, p, seen, lanes)
        t, addresses, patch = _read(h, points[:, None].expand(n, 4, 2), seen)
        assert torch.equal(addresses, expected[:, None].expand(n, 4, 5))
        assert torch.equal(t[..., 0], values.expand(n, 4, 5))
        assert (t[..., 6:] == 1.).all() and (patch >= 0).all()


def test_held_pose_occlusion_and_reset_never_substitute_a_missing_source():
    h, step, p, seen, lanes = _inputs(3)
    seen.zero_()
    seen[:, 8, 14] = 1.
    p[:, 16, 29] = .25
    h = b.update(h.requires_grad_(), step.requires_grad_(), p.requires_grad_(), seen.requires_grad_(), lanes)
    assert not h.requires_grad
    original = h[..., :-4].clone()
    turn = torch.tensor([[0., 0., math.pi / 2.]]).expand(3, 3)
    move = torch.tensor([[.04, 0., 0.]]).expand(3, 3)
    b.update(h, turn, p, seen, lanes[:0], inplace=True)
    b.update(h, move, p, seen, lanes[:0], inplace=True)
    assert torch.equal(h[..., :-4], original)
    # (.07,.03) in today's heading -> (-.03,.11) in the source crop.
    centres = torch.tensor([.07, .03]).expand(3, 4, 2).requires_grad_()
    unseen = torch.zeros_like(seen)
    b.update(h, step, p, unseen, lanes[1:2], inplace=True)
    h[2].zero_()
    tokens, addresses, patch = _read(h, centres, unseen)
    assert addresses[0, 0].tolist() == [16*b.FINE_W+29, -1, -1, -1, -1]
    assert (addresses[1:] == -1).all() and (patch[1:] == -1).all()
    assert (tokens[2] == -1.).all() and (tokens[:, :, 1:] == -1.).all()
    expected = torch.tensor([.75, 0., 0., 3*b.DT, .9375, .75, 4/25, 1.])
    torch.testing.assert_close(tokens[0, 0, 0], expected, atol=.0001, rtol=0.)
    expected[-1] = 0.  # stale reading remains useful, but cannot count as a fresh read
    torch.testing.assert_close(tokens[1, 0, 0], expected, atol=.0001, rtol=0.)
    h[..., -1] = b.TTL
    assert (_read(h, centres, seen)[0] == -1.).all()


def test_missing_invalid_or_outside_cells_never_look_safe():
    h, step, p, seen, lanes = _inputs(1)
    centres = torch.tensor([[[-.35, -.47], [float("nan"), 0.], [1., 0.], [0., 1.]]])
    p[0, 2, 0] = torch.nan
    p[0, 0, 2] = 1.01
    p[0, :, -2:] = 1.  # must not wrap into the left boundary
    h = b.update(h, step, p, seen, lanes)
    tokens, addresses, patch = _read(h, centres, seen)
    assert addresses[0, 0].tolist() == [0, -1, -1, -1, -1]
    assert (addresses[0, 1:] == -1).all()
    assert torch.isfinite(tokens).all() and (tokens[..., 0] != -1.).sum() == 1
    assert (patch[0, 0, 0] >= 0).sum() == 7
    assert (patch[0, 0, 1:] == -1).all()  # masked centre invalidates the entire patch
    assert tokens[0, 0, 0, 4:].tolist() == pytest.approx([1., 1., 7/25, 1.], abs=.0002)
    with pytest.raises(ValueError):
        b.read_candidates(h[:, :, :b.SLOT], centres, seen)


def test_select_each_point_independently_and_include_24mm_miss():
    h, step, p, seen, lanes = _inputs(1)
    centres = torch.tensor([.239, .13]).expand(1, 4, 2)
    p.fill_(.25)
    b.update(h, step, p, seen, lanes, inplace=True)
    p.zero_()
    # A 24 mm forward error from x=.239 crosses two cell boundaries.
    p[0, 31, 30] = 1.
    seen[0, 16, 15] = 0.  # +45 mm target unavailable in the latest slot
    b.update(h, step, p, seen, lanes, inplace=True)
    tokens, addresses, patch = _read(h, centres, seen)
    assert (patch[0, 0, 0] == 31*b.FINE_W + 30).sum() == 1
    assert tokens[0, 0, 0, 4:].tolist() == pytest.approx([24/25, 0., 1., 1.], abs=.0002)
    assert addresses[0, 0, 1] == -1 and (patch[0, 0, 1] == -1).all()
    assert tokens[0, 0, 1, 4:].tolist() == [.75, .75, 1., 0.]


def test_separate_opposite_toy_labels_in_one_old_cell_and_match_streaming_eval():
    batch, pose = _example(4, 1)
    batch["fresh"][:2] = True
    batch["sole_xy"][2, 0, :2] = torch.tensor([[.21, .13], [.23, .13]])
    batch["sole_surface_peak_n"][2, 0, :2] = 120.  # flat ground can also exert force
    batch["sole_toy_peak_n"][2, 0, 1] = 1.
    batch["done"][2, 0] = True
    xy, origin = batch["sole_xy"][2], pose[1]
    assert _landing_cell(xy, origin)[0][0, 0] == _landing_cell(xy, origin)[0][0, 1]
    labels = pack_sole_labels(batch, pose.requires_grad_(), fine=True)
    assert not any(v.requires_grad for v in labels.values())
    z = torch.zeros(2, 1, b.FINE_H, b.FINE_W, requires_grad=True)
    loss, stats = sole_sums(z, labels)
    assert stats["sole_field_count"] == 2
    loss.backward()
    assert z.grad.count_nonzero() == 2 and z.grad[1, 0, 28, 30] > 0 > z.grad[1, 0, 29, 30]
    probs = torch.full((4, 1, b.FINE_H, b.FINE_W), torch.nan)
    probs[1, 0, 28:30, 30] = torch.tensor([.25, .75])
    seen = torch.isfinite(probs)
    expected = sole_eval(probs, batch, pose, seen)
    assert expected["sole_field_fl_actual"] == 0. and expected["sole_field_fr_actual"] == 1.
    assert expected["sole_field_fl_brier"] == expected["sole_field_fr_brier"] == .0625
    assert expected["sole_field_rr_count"] == 0 and "sole_field_rr_brier" not in expected
    assert expected["sole_field_brier"] == .0625 and expected["sole_field_count"] == 2
    assert _streaming(probs, batch, pose, seen).report() == expected
    coarse = torch.ones(4, 1, b.H, b.W, dtype=torch.bool)
    assert _streaming(probs, batch, pose, coarse).report() == expected
