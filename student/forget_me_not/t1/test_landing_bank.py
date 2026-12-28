"""The spatial FIFO is detached, frame-causal and safe under partial resets."""
import math

import pytest
import torch

from .landing_bank import DT, H, READ_WIDTH, RECENT, SLOT, TTL, W, read, update
from .risk_field import grid_centres


def _inputs(n, device="cpu"):
    p = torch.zeros(n, H, W, device=device)
    return (torch.zeros(n, RECENT, SLOT, device=device), torch.zeros(n, 3, device=device),
            p, torch.ones_like(p), torch.arange(n, device=device))


def _tokens(bank, centres, seen):
    result = read(bank, centres, seen)
    assert result.dtype == torch.float16 and result.shape == (len(bank), READ_WIDTH)
    assert READ_WIDTH == 384 and SLOT == 772 and RECENT == 8
    assert not result.requires_grad
    return result.view(len(bank), 4, RECENT, 12).float()


def test_patch_order_offset_invalid_values_and_no_gradient():
    h, step, p, seen, ids = _inputs(1)
    c = grid_centres("cpu")
    centres = torch.stack((c[12, 11], c[2, 4], c[31, 23], c[6, 8]))[None]
    centres[0, 0] += torch.tensor([.01, -.005])
    p[0, 11:14, 10:13] = torch.arange(9).view(3, 3) / 8.
    p[0, 2, 4] = float("nan")
    p[0, 2, 5] = 1.01
    seen[0, 6, 8] = 0.
    bank = update(h.requires_grad_(), step.requires_grad_(), p.requires_grad_(), seen.requires_grad_(), ids)
    assert not bank.requires_grad and not h.any()
    tokens = _tokens(bank, centres.requires_grad_(), torch.ones_like(seen))
    assert (tokens[:, :, :-1] == -1).all()
    patch, bad, corner, hole = tokens[0, :, -1]
    torch.testing.assert_close(patch[:9], 1. - torch.arange(9) / 8.)
    torch.testing.assert_close(patch[9:], torch.tensor([.25, -.125, 0.]))
    assert bad[4] == bad[5] == -1. and bad[3] == 1.
    assert corner[:9].tolist() == [1., 1., -1., 1., 1., -1., -1., -1., -1.]
    assert hole[4] == -1.


def test_held_translation_current_visibility_and_age():
    h, step, p, seen, ids = _inputs(1)
    seen.zero_()
    seen[0, 16, 11] = 1.
    p[0, 16, 11] = .25
    bank = update(h, step + .2, p, seen, ids)
    raster = bank[..., :-4].clone()
    centres = grid_centres("cpu")[14, 11].expand(1, 4, 2)
    step[:, 0] = .01
    for _ in range(8):
        bank = update(bank, step, p, seen, ids[:0])
    # Live visibility must correspond to today's coordinate, not the source.
    assert (_tokens(bank, centres, seen) == -1.).all()
    seen[0, 14, 11] = 1.
    token = _tokens(bank, centres, seen)[0, 0, -1]
    assert token[4] == .75 and token[11].item() == pytest.approx(8 * DT, abs=.0001)
    assert (token[:9] >= 0.).sum() == 1
    assert torch.equal(raster, bank[..., :-4])
    bank[..., -1] = TTL
    assert (_tokens(bank, centres, seen) == -1.).all()


def test_turn_maps_all_nine_points_in_current_heading_then_composes_translation():
    h, step, p, seen, ids = _inputs(1)
    p[0, 7:10, 13:16] = torch.arange(9).view(3, 3) / 8.
    bank = update(h, step, p, seen, ids)
    turn = torch.tensor([[0., 0., math.pi / 2.]])
    move = torch.tensor([[.04, 0., 0.]])
    bank = update(update(bank, turn, p, seen, ids[:0]), move, p, seen, ids[:0])
    # Current (.06,.02) -> source (-.02,.10); +X now points to source +Y.
    centres = grid_centres("cpu")[10, 12].expand(1, 4, 2)
    patch = _tokens(bank, centres, seen)[0, 0, -1, :9]
    expected = 1. - torch.tensor([6., 3., 0., 7., 4., 1., 8., 5., 2.]) / 8.
    torch.testing.assert_close(patch, expected)
    # A missing CURRENT neighbour masks only the corresponding source cell.
    seen[0, 9, 12] = 0.
    expected[1] = -1.
    torch.testing.assert_close(_tokens(bank, centres, seen)[0, 0, -1, :9], expected)


def test_fifo_async_strided_storage_inplace_parity_and_resets():
    h, step, p, seen, ids = _inputs(3)
    backing = torch.zeros(3, RECENT * SLOT + 12)
    out = backing[:, 3:-9].view_as(h)
    centres = grid_centres("cpu")[11, 12].expand(3, 4, 2)
    for t in range(10):
        p.fill_(t / 16.)
        active = ids if t == 0 else ids[:1]
        h = update(h, step, p, seen, active)
        updated = update(out, step, p, seen, active, inplace=True)
        assert updated.data_ptr() == out.data_ptr()
        torch.testing.assert_close(h, out)
    assert not backing[:, :3].any() and not backing[:, -9:].any()
    out[2].zero_()
    tokens = _tokens(out, centres, seen)
    torch.testing.assert_close(tokens[0, 0, :, 4], 1. - torch.arange(2, 10) / 16.)
    assert (tokens[1, :, :-1] == -1.).all()
    assert tokens[1, 0, -1, 4] == 1.
    assert (tokens[2] == -1.).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Graph")
def test_capture_and_replay():
    h, step, p, seen, ids = _inputs(2, "cuda")
    centres = grid_centres("cuda")[11, 12].expand(2, 4, 2)
    def tick():
        return read(update(h, step, p, seen, ids, inplace=True), centres, seen)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        tick()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = tick()
    p.fill_(1.)
    graph.replay()
    assert (out.view(2, 4, RECENT, 12)[:, :, -1, 4] == 0.).all()
