"""Geometry only. No robot assets, physics engine or learned weights required."""

from types import SimpleNamespace

import pytest
import torch

from t1.foothold_safety import footprint_safe


def _toy(kind, x=0., y=0., a=.02, b=.01):
    return SimpleNamespace(kind=kind, x=x, y=y, a=a, b=b)


def _candidates(points):
    return torch.tensor(points).expand(4, -1, 2)


@pytest.mark.parametrize("kind", ["box", "cylinder", "sphere"])
def test_center_clear_but_foot_and_rolling_wheel_overlap(kind):
    task = SimpleNamespace(toys=[_toy(kind)])
    points = _candidates([[.022, 0.], [.044, 0.], [.0441, 0.], [.092, 0.], [.0921, 0.]])
    ok = footprint_safe(task, points, torch.eye(3))
    assert ok[:2].tolist() == [[False, False, True, True, True]] * 2
    assert ok[2:].tolist() == [[False, False, False, False, True]] * 2


def test_front_rounded_corner_and_entire_wheel_width():
    task = SimpleNamespace(toys=[_toy("box")])
    points = _candidates([[.036, .026], [.038, .028], [.091, .027], [.091, .0271]])
    ok = footprint_safe(task, points, torch.eye(3))
    assert ok[0, :2].tolist() == [False, True]
    assert ok[2, 2:].tolist() == [False, True]


@pytest.mark.parametrize("kind", ["box", "sphere"])
def test_wheel_yaw_and_compacted_candidates_match_full_search(kind):
    task = SimpleNamespace(toys=[_toy(kind, a=.01, b=.01)])
    angles = torch.tensor([0., torch.pi / 2, torch.pi / 4])
    r = torch.eye(3).repeat(3, 1, 1)
    r[:, 0, 0] = r[:, 1, 1] = angles.cos()
    r[:, 0, 1], r[:, 1, 0] = -angles.sin(), angles.sin()
    points = _candidates([[.065, 0.], [0., .065], [.045, .045], [.045, -.045]])
    points = points.expand(3, 4, 4, 2)
    ok = footprint_safe(task, points, r)
    assert ok[0, 2].tolist() == [False, True, True, True]
    assert ok[1, 2].tolist() == [True, False, True, True]
    assert ok[2, 2].tolist() == [True, True, False, True]
    env, leg = torch.tensor([2, 0, 1, 2]), torch.tensor([0, 2, 3, 1])
    compact = footprint_safe(task, points[env, leg], r[env], leg)
    assert torch.equal(compact, ok[env, leg])
    batched = footprint_safe(task, points.expand(2, -1, -1, -1, -1), r.expand(2, -1, -1, -1))
    assert torch.equal(batched, ok.expand_as(batched))


def test_new_layout_outside_grid_empty_and_nonfinite():
    task = SimpleNamespace(toys=[])
    points = _candidates([[5., 2.], [float("nan"), 0.], [0., float("inf")]])
    assert footprint_safe(task, points, torch.eye(3)).tolist() == [[True, False, False]] * 4
    task.toys = [_toy("box")]
    assert footprint_safe(task, points, torch.eye(3))[:, 0].all()
    task.toys.append(_toy("cylinder", x=5., y=2.))
    assert not footprint_safe(task, points, torch.eye(3)).any()
