"""Exercise the geometry-to-actor contract independently of Lab."""
import torch

from .map_history import MAX_WHEEL_YAW, WHEEL_MAP_WIDTH, read_history, update_history
from .mix_i import impact_costs
from .risk_field import H, W, field_sums, pack_field_labels
from .sync_read import RECENT
from .test_wheel_field import _pose, _terrain


def test_assembly_targets_respect_frame_order_and_validity_in_backward():
    task = _terrain()
    task.hm.nx, task.hm.ny = task.hm.h.shape
    task.hm.toy_margin = torch.ones_like(task.hm.h)
    left, right = _pose(task, 0., -.058415), _pose(task, 0., .058415)
    pose = torch.tensor([[left, left], [right, right], [right, left]])
    fresh = torch.tensor([[True, False], [False, True], [True, True]])
    valid = torch.ones_like(fresh)
    valid[2, 1] = False
    target, keep = pack_field_labels(pose, valid, fresh, task, 2, wheel_risk=True)
    assert keep.tolist() == [[True, True], [True, False]]
    assert target[:, :, 1:, 9, 12].tolist() == [[[1., 0.], [0., 1.]], [[0., 1.], [0., 0.]]]
    grid = torch.zeros(2, 2, 4, H, W)
    grid[:, :, 3, 9, 12] = 1.
    z = torch.zeros_like(target, dtype=torch.float32, requires_grad=True)
    loss, metrics = field_sums(z, target, grid, keep, 1.)
    assert metrics["wheel_field_brier"] == .75
    loss.backward()
    assert z.grad[0, 0, 1, 9, 12] < 0 < z.grad[0, 0, 2, 9, 12]
    assert not z.grad[1, 1].any() and not z.grad[..., 0, 0].any()


def test_heading_guard_and_sided_fifo():
    maps = torch.zeros(2, RECENT, WHEEL_MAP_WIDTH + 4)
    prob = torch.tensor([.125, 1., 0.])[None, :, None, None].expand(2, 3, H, W)
    ids = torch.arange(2)
    maps = update_history(maps, torch.zeros(2, 3), prob, torch.ones(2, H, W), ids)
    maps[1, -1, -2] = MAX_WHEEL_YAW + .01
    weights = torch.zeros(2, RECENT)
    weights[:, -1] = 1.
    read = read_history(maps, weights).view(2, 4, -1)
    assert read[0, :, 0].tolist() == [.125, 1., 0., 1.]
    assert not read[1].any()


def test_tire_or_housing_and_both_pay_one_rear_penalty():
    tire = torch.tensor([[0., 0.], [89.74, 0.], [89.74, 83.], [0., 0.]])
    assembly = torch.tensor([[89.74, 0.], [89.74, 0.], [89.74, 83.], [0., 0.]])
    batch = dict(wheel_peak_n=tire, body_peak_n=assembly.amax(1), valid=torch.ones(4, dtype=torch.bool))
    baseline = impact_costs(batch, track_landing=False)
    new = impact_costs(dict(batch, wheel_assembly_peak_n=assembly), track_landing=False)
    torch.testing.assert_close(new["rear_contact"], torch.tensor([.1, .1, .1, 0.]))
    assert baseline["rear_contact"][0] == 0.
    for name in ("impact_hard", "impact_excess"):
        torch.testing.assert_close(baseline[name], new[name])
