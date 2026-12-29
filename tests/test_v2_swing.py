"""Wheel assembly sweep tests independent of the private robot MJCF."""

from types import SimpleNamespace

import pytest
import torch

from t1.course import Toy
from t1.eth.heightmap import HeightMap
from t1.foothold_safety import HUB_OFFSET, HUB_RADIUS, PAD, TIRE_RADIUS
from t1.gait import PrecisionTrot
from t1.precision import LandingClearance
from t1.swing_clearance import wheel_swing_lift


def _scene(x, y, h, width=.012):
    toy = Toy("box", x, y, width, width, h, "")
    a = torch.arange(-100, 101) * .005
    mask = ((a[:, None] - x).abs() <= width) & ((a - y).abs() <= width)
    hm = HeightMap(mask.float() * h, (-.5, -.5), .005)
    task = SimpleNamespace(hm=hm, gait=PrecisionTrot("cpu"), home=a, toys=[toy], teacher_v2=True)
    task.landing_clearance = LandingClearance(task)
    # Superpose the two rear paths to isolate which side of a wheel is checked.
    start = torch.zeros(1, 4, 3)
    start[..., 0] = -.18
    end = -start[..., :2]
    return task, start, end, torch.eye(3)[None]


@pytest.mark.parametrize("sign,index", [(-1, 2), (1, 3)])
def test_housing_only_sweep_mirrors_with_leg_and_heading(sign, index):
    task, start, end, rotation = _scene(0., sign * HUB_OFFSET, .050)
    legacy = task.landing_clearance.lift(task, start[..., :2], end, rotation)
    assert not legacy.any()
    a = wheel_swing_lift(task, start, end, rotation, legacy)
    expected = torch.zeros_like(a)
    expected[0, index] = .050 - (TIRE_RADIUS - HUB_RADIUS - PAD)
    torch.testing.assert_close(a, expected)
    # Same world obstacles, opposite base heading: inboard is now reversed.
    rotation[:, :2, :2] *= -1.
    b = wheel_swing_lift(task, start, end, rotation, legacy)
    torch.testing.assert_close(b[:, 2:], expected[:, 2:].flip(-1))


def test_low_obstacle_and_bare_ground_preserve_existing_lift():
    task, start, end, rotation = _scene(0., -HUB_OFFSET, .025)
    legacy = torch.tensor([[.012, .021, 0., .013]])
    for terrain in (.025, .0):
        task.hm.h.clamp_max_(terrain)
        result = wheel_swing_lift(task, start, end, rotation, legacy)
        torch.testing.assert_close(result, legacy)


def test_tire_lift_is_phase_dependent_and_saturates():
    # The same obstacle on approach/descent leaves less time for lift.
    lifts = []
    for x in (-.14, 0., .14):
        task, start, end, rotation = _scene(x, 0., .030)
        legacy = torch.zeros(1, 4)
        a = wheel_swing_lift(task, start, end, rotation, legacy)
        assert not a[..., :2].any()
        assert a[0, 2] == a[0, 3]
        lifts.append(a[0, 2].item())
    assert lifts[1] == pytest.approx(.030 + PAD)
    assert lifts[0] == lifts[2] == pytest.approx(task.gait.extra_lift)


def test_uses_live_heightmap_and_arbitrary_leading_dimensions():
    task, start, end, rotation = _scene(0., HUB_OFFSET, .07)
    start = start.expand(2, 3, 4, 3).requires_grad_()
    end = end.expand(2, 3, 4, 2)
    rotation = rotation.expand(2, 3, 3, 3)
    legacy = torch.zeros(2, 3, 4)
    a = wheel_swing_lift(task, start, end, rotation, legacy)
    assert not a.requires_grad and a.shape == legacy.shape and (a[..., 3] > 0.).all()
    task.hm.h.zero_()
    torch.testing.assert_close(wheel_swing_lift(task, start, end, rotation, legacy), legacy)


def test_hub_only_landing_and_live_scene_replacement():
    from dataclasses import replace
    from t1.foothold_safety import footprint_safe, refresh_index

    task, _, _, R = _scene(.15, 0., .045, width=.005)
    xy = torch.tensor([[.15, HUB_OFFSET], [.25, HUB_OFFSET]]).expand(1, 4, -1, 2)
    expected = torch.tensor([False, True])
    for j, (x, height, reuse) in enumerate(((.15, .045, None), (.25, .045, True),
                                            (.25, .025, False), (.15, .045, False))):
        if j:
            task.toys = [replace(task.toys[0], x=x, h=height)]
            assert task.landing_clearance.refresh(task) is reuse
            assert refresh_index(task, "cpu") is reuse
        valid = footprint_safe(task, xy, R)
        assert valid[0, [0, 1, 3]].all()
        assert torch.equal(valid[0, 2], (torch.ones_like(expected) if j == 2
                                         else expected.flip(0) if j == 1 else expected))
        full = task.landing_clearance.gap(xy.transpose(1, 2), R[:, None])
        assert torch.equal(valid[0, 2], full[0, :, 2] > 0)
        assert torch.equal(footprint_safe(task, xy[:, 2], R, torch.tensor([2])), valid[:, 2])
        if j == 0:
            sdf = task.landing_clearance.hub_field.h.data_ptr()
            table = task._footprint_index[3].data_ptr()
        if j == 1:
            assert task.landing_clearance.hub_field.h.data_ptr() == sdf
            assert task._footprint_index[3].data_ptr() == table
