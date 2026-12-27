"""Static teacher V2 landing checks, no trained weights or assets required."""

from dataclasses import replace
import math
from types import SimpleNamespace

import pytest
import torch

from t1.course import Toy, layout, FAN_HALF_WIDTH
from t1.foothold_safety import HUB_OFFSET, footprint_safe
from t1.precision import LandingClearance


def _task(*toys, v2=True):
    return SimpleNamespace(toys=toys, teacher_v2=v2, home=torch.zeros(1))


def _rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))


@pytest.mark.parametrize("kind", ["box", "cylinder"])
def test_housing_only_collision_height_clearance_and_lateral_pad(kind):
    toy = Toy(kind, 0., 0., .005, .005, .045, "")
    task = _task(toy, v2=False)
    points = torch.tensor([[0., y] for y in (HUB_OFFSET, -HUB_OFFSET, .090415, .091415)]).expand(4, -1, 2)
    assert footprint_safe(task, points, torch.eye(3)).all()
    # Switch in the same scene. Changing just the toy top must also rebuild
    # the index. The safety margin admits 25 mm but blocks 29 mm.
    task.teacher_v2 = True
    for height in (.045, .025, .029):
        task.toys = (replace(toy, h=height),)
        ok = footprint_safe(task, points, torch.eye(3))
        if height == .025:
            assert ok.all()
        else:
            assert ok[:2].all()
            assert ok[2:].tolist() == [[False, True, False, True], [True, False, True, True]]


@pytest.mark.parametrize("angle", [0., math.pi / 2, -.708])
def test_heading_and_height_dependent_housing_extent(angle):
    # A 45 mm tall toy reaches ~34 mm forward on the padded cylinder, plus
    # the box's own 5 mm half-length. The full tyre still excludes low tips.
    toy = Toy("box", 0., 0., .005, .005, .045, "", yaw=angle)
    task = _task(toy)
    R = _rotation(angle)
    points = torch.tensor([[.038, HUB_OFFSET], [.040, HUB_OFFSET], [.038, -HUB_OFFSET], [.076, 0.]])
    points = (points @ R[:2, :2].T).expand(4, -1, 2)
    ok = footprint_safe(task, points, R)
    assert ok[2:].tolist() == [[False, True, True, False], [True, True, False, False]]


def test_rotated_compound_hard_and_soft_geometry_are_consistent():
    # The long axis is world Y. Query close to a tip and outside a long side.
    bar = Toy("box", .5, 0., .050, .010, .025, "", yaw=math.pi / 2)
    spot = Toy("cylinder", .8, 0., .005, .005, .045, "")
    task = _task(replace(bar, kind="composite", parts=(bar, spot)))
    points = torch.tensor([[.50, .064], [.55, 0.], [.80, HUB_OFFSET]]).expand(4, -1, 2)
    ok = footprint_safe(task, points, torch.eye(3))
    assert ok[:2].tolist() == [[False, True, True]] * 2
    assert ok[2:].tolist() == [[False, False, False], [False, False, True]]
    clearance = LandingClearance(task)
    probes = torch.tensor([[.50, .04], [.54, 0.], [.80, 0.]])
    assert (clearance.field.query(probes) < 0.).tolist() == [True, False, True]
    assert (clearance.hub_field.query(probes) < 0.).tolist() == [False, False, True]
    task.teacher_v2 = False
    assert LandingClearance(task).hub_field is None
    assert footprint_safe(task, points, torch.eye(3))[2, 2]


def test_soft_hub_margin_is_differentiable_and_lateralized():
    toy = Toy("box", 0., 0., .01, .01, .065, "")
    task = _task(toy)
    R = torch.stack([_rotation(a) for a in (0., math.pi / 2)])
    xy = torch.tensor([[0., HUB_OFFSET + .023]]).expand(4, 2)
    feet = (xy @ R[:, :2, :2].transpose(-1, -2)).requires_grad_()
    clearance = LandingClearance(task)
    margin = clearance.gap(feet, R)
    assert margin.shape == (2, 4)
    assert (margin[:, 2] < 0).all() and (margin[:, [0, 1, 3]] > 0).all()
    margin[:, 2].sum().backward()
    torch.testing.assert_close(feet.grad[:, 2], R[:, :2, 1], atol=1e-5, rtol=0.)
    # Same margin for scoring the full candidate matrix and arbitrary batch ranks.
    candidates = feet[:, 2:, None, :].expand(2, 2, 49, 2)
    axes = R[:, :2, :2].transpose(-1, -2)
    query = clearance.hub_gap(candidates, axes)
    assert query.shape == (2, 2, 49)
    torch.testing.assert_close(query[:, 0], margin[:, 2:3].expand(2, 49))
    assert LandingClearance(_task(replace(toy, h=.025))).hub_field is None


@pytest.mark.parametrize("shapes", ["rich", "varied", "unseen"])
def test_v2_only_tightens_rear_and_compact_equals_batched(shapes):
    toys = layout(35, 96, "deploy", FAN_HALF_WIDTH, shapes)
    task = _task(*toys)
    R = torch.stack([_rotation(a) for a in (0., 1., -1.5)])
    points = torch.rand(3, 4, 49, 2, generator=torch.Generator().manual_seed(71))
    points[..., 0] = points[..., 0] * 2.6 + .3
    points[..., 1] = points[..., 1] * 2.2 - 1.1
    v2 = footprint_safe(task, points, R)
    leg = torch.arange(4).repeat(3)
    env = torch.arange(3).repeat_interleave(4)
    assert torch.equal(footprint_safe(task, points[env, leg], R[env], leg), v2.flatten(0, 1))
    assert torch.equal(footprint_safe(task, points[None], R[None]), v2[None])
    task.teacher_v2 = False
    legacy = footprint_safe(task, points, R)
    assert torch.equal(v2[:, :2], legacy[:, :2])
    assert not (v2 & ~legacy).any()
    assert (~v2 & legacy).any()


def test_nonfinite_heading_and_candidates_invalid():
    task = _task()
    R = torch.eye(3).repeat(2, 1, 1)
    R[1, 0, 0] = torch.nan
    points = torch.zeros(2, 4, 49, 2)
    points[0, 3, 11] = torch.inf
    ok = footprint_safe(task, points, R)
    assert not ok[1].any() and ok[0].sum() == 195
