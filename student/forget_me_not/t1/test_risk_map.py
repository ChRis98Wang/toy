"""Geometry regression on the actual evidence state, no sim or learned weights."""
import math

import pytest
import torch
from torch import nn

from .risk_field import DT, GRAVITY_TICKS, TTL, RiskFieldHead, grid_centres


class _Pixels(nn.Module):
    """Inject projected metres directly, after depth denoising and plane fitting."""
    def dense_projection(self, depth, gravity):
        x, y, relief, visible = depth.unbind(-1)
        return x, y, relief, 1. - relief, visible.bool()


class _Map:
    def __init__(self, n=1, mode="anchored"):
        self.head = RiskFieldHead(8)
        self.head.map_mode = mode
        self.head.sensor = _Pixels()
        self.state = torch.zeros(n, self.head.state_size)
        self.window = torch.zeros(n, GRAVITY_TICKS, 3)
        self.gravity = torch.zeros(n, GRAVITY_TICKS + 1, 3)
        self.gravity[:, :, -1] = -1.

    def tick(self, step=(0., 0., 0.), *, pixels=None, age=0., ids=None):
        n = len(self.state)
        motion = torch.as_tensor(step, dtype=torch.float32).expand(n, 3)
        self.window = torch.cat((self.window[:, 1:], motion[:, None]), 1)
        if ids is None:
            ids = torch.arange(n if pixels is not None else 0)
        if pixels is not None:
            pixels = torch.as_tensor(pixels, dtype=torch.float32).reshape(1, 1, -1, 4).expand(n, 1, -1, 4)
        ages = torch.as_tensor(age, dtype=torch.float32).expand(n)
        view, history = self.head.update_grid(self.state, motion, pixels, self.gravity, self.window, ages, ids)
        self.state = self.head.pack_state(view[:, 0] * 0., view, history)
        return view


def _point(x=.34, y=.02, raised=1., seen=1.):
    return [x, y, raised, seen]


def _mass_centre(view):
    mass = view[0, 0]
    return (grid_centres("cpu") * mass[..., None]).sum((0, 1)) / mass.sum()


@pytest.mark.parametrize("patch", (False, True))
def test_no_recursive_diffusion(patch):
    legacy, fixed = _Map(mode="legacy"), _Map()
    pixels = [_point()]
    if patch:
        pixels.extend([_point(*xy, raised=0.) for xy in grid_centres("cpu")[7:25, 3:21].reshape(-1, 2)])
    for model in (legacy, fixed):
        model.tick(pixels=pixels)
    for i in range(1, 13):
        old = legacy.tick((.01, 0., 0.))
        view = fixed.tick((.01, 0., 0.))
        if i % 4 == 0:
            torch.testing.assert_close(_mass_centre(view), torch.tensor([.34 - .01 * i, .02]))
            assert float(view[0, 0].max()) > .9999
        if i == 8:
            assert float(old[0, 0].max()) == pytest.approx(.31146 if patch else .75**8, abs=.0001)
            assert float(_mass_centre(old)[0]) == pytest.approx(.26 if patch else .34, abs=.0001)
        if i == 12 and not patch:
            assert not old[0, 3].any()


def test_half_cells_and_unrelated_fresh_returns_do_not_poison_age():
    s = _Map()
    s.tick(pixels=_point())
    view = s.tick((.02, .02, 0.))
    seen = view[0, 3].bool()
    assert seen.sum() == 4 and (view[0, 0, seen] > .999).all()
    torch.testing.assert_close(view[0, 2, seen], torch.full((4,), DT/TTL))
    for _ in range(7):
        view = s.tick((.02, .02, 0.), pixels=_point(.75, .34, raised=0.))
    torch.testing.assert_close(_mass_centre(view), torch.tensor([.18, -.14]))
    assert float(view[0, 0].max()) > .999
    assert float(view[0, 2][view[0, 0] > .999].item()) == pytest.approx(8*DT/TTL, abs=1e-5)


def test_partial_reset_newer_overwrite_and_expiry_from_exposure():
    s = _Map(3)
    s.tick(pixels=_point())
    s.state[0] = 0.
    view = s.tick(pixels=_point(raised=0.), age=[.0, .12, .0], ids=torch.tensor([1, 2]))
    assert not view[0, 3].any()
    assert view[1, 0].max() > .999  # an older packet cannot erase the obstacle
    assert view[2, 0].max() < 1.e-5 and view[2, 1].max() > .999
    for _ in range(round(TTL / DT) - 2):
        view = s.tick()
    assert view[1, 3].any()
    view = s.tick(pixels=_point(seen=0.))
    assert not view[1, 3].any() and view[2, 3].any()
    view = s.tick(pixels=_point(), age=[float("nan"), -.1, .25])
    assert not view[:, 3].any() and (view[:, 2] == 1.).all()


def test_delayed_observation_during_turn_and_forward_motion():
    s = _Map()
    s.tick()
    s.tick((0., 0., math.pi/2))
    view = s.tick((.04, 0., 0.), pixels=_point(.30, .14), age=2*DT)
    torch.testing.assert_close(_mass_centre(view), torch.tensor([.10, -.30]))
    assert float(view[0, 2, 11, 4]) == pytest.approx(2*DT/TTL, abs=1.e-5)
    view = s.tick((-.04, 0., -math.pi/2))
    torch.testing.assert_close(_mass_centre(view), torch.tensor([.30, .14]))


def test_rotating_observer_returns_and_no_border_wrap():
    s = _Map()
    s.tick(pixels=_point(.18, .06))
    for sign in (1., -1.):
        for _ in range(32):
            view = s.tick((0., 0., sign * math.pi/64))
            assert view[0, 0].max() > .999
    torch.testing.assert_close(_mass_centre(view), torch.tensor([.18, .06]))
    for dx in (2., -2.):
        assert not s.tick((dx, 0., 0.))[0, 3].any()


def test_reference_size_and_unknown_mode():
    head = RiskFieldHead(8)
    assert head.map_mode == "anchored"
    params = tuple(head.state_dict())
    size = head.state_size
    head.map_mode = "legacy"
    assert size > head.state_size and tuple(head.state_dict()) == params
    head.map_mode = "unknown"
    with pytest.raises(ValueError, match="propagation"):
        _ = head.state_size


def test_neighbouring_floor_survives_exact_alignment():
    s = _Map()
    patch = [_point(*xy, raised=0.) for xy in grid_centres("cpu")[7:25, 3:21].reshape(-1, 2)]
    view = s.tick(pixels=[*patch, _point()])
    assert (view[0, 1] > .999).sum() == len(patch) - 1
    assert (view[0, 0] > 0.).sum() == 1


def test_unobserved_rear_is_accounted_for_in_evaluation(monkeypatch):
    from . import risk_field as field
    target = torch.zeros(1, field.H, field.W)
    target[0, 2, 1] = 1.
    monkeypatch.setattr(field, "field_labels_for_poses", lambda *args: target)
    probabilities = target[None]
    valid = torch.tensor([[True]])
    for flag in (True, False):
        mask = torch.full_like(probabilities, flag)
        row = field.field_report(probabilities, mask, torch.zeros(1, 1, 4), valid, None)
        assert row["rear_cells"] == 9 * field.W
        assert row["rear_near_cells"] == 1 and row["rear_near_observed"] == int(flag)
        assert row["rear_brier"] == (0. if flag else .25)


@torch.no_grad()
def test_single_raw_tof_exposure_to_rear_sector():
    """One 7 x 6 x 5 cm box, perfect odometry, 0.5 m/s. Isolate retention."""
    import numpy as np
    from .test_footprint_tof import _scene
    from .tof_reduce import reduce_depth

    raw, gravity, _ = _scene(block=(.84, .16, .05), raw=True)
    depth = torch.from_numpy(reduce_depth(np, raw.numpy()))[None]
    model = RiskFieldHead(8).eval()
    for mode in ("legacy", "anchored"):
        model.map_mode = mode
        state = torch.zeros(1, model.state_size)
        for k in range(121):
            step = torch.tensor([[.01 if k else 0., 0., 0.]])
            ids = torch.arange(0 if k else 1)
            view, history = model.update_grid(
                state, step, depth, gravity.expand(1, GRAVITY_TICKS + 1, 3),
                torch.zeros(1, GRAVITY_TICKS, 3), torch.zeros(1), ids)
            prob = model(view, torch.zeros(1, 8)).sigmoid()
            state = model.pack_state(prob, view, history)
            if k == 100:
                if mode == "legacy":
                    assert view[0, 0].max() < .001
                else:
                    assert view[0, 0].max() > .999
                    torch.testing.assert_close(_mass_centre(view), torch.tensor([-.16, .16]), atol=.001, rtol=0.)
        if mode == "anchored":
            assert not view[0, 3].any()
