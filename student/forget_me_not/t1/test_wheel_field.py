"""Dense assembly supervision, independent of the simulator and sensor encoder."""
from types import SimpleNamespace

import pytest
import torch

from . import wheel_field
from .risk_field import H, W, grid_centres


def _terrain():
    hm = SimpleNamespace(h=torch.zeros(17, 19), ox=.31, oy=-.12, res=.015)
    hm.h[2, 7] = .045
    return SimpleNamespace(hm=hm)


def _pose(task, dx, dy, heading=(1., 0.), cell=(9, 12)):
    """Place the terrain sample at [2, 7] at this offset from a wheel centre."""
    g = grid_centres("cpu")[cell]
    x, y = g[0] + dx, g[1] + dy
    c, s = heading
    hm = task.hm
    return [hm.ox + 2 * hm.res - c*x + s*y, hm.oy + 7 * hm.res - s*x - c*y, 2*c, 2*s]


@pytest.mark.parametrize("heading", [(1., 0.), (0., 1.), (-.6, -.8)])
def test_combined_tire_and_side_specific_housing(heading):
    task = _terrain()
    poses = torch.tensor([_pose(task, x, y, heading) for x, y in (
        (0., 0.), (0., -.058415), (0., .058415), (.069, 0.), (.085, 0.),
        (.050, -.058415), (0., .101),
    )], requires_grad=True)
    labels = wheel_field.wheel_field_labels(poses, task)
    assert labels.shape == (7, 2, H, W)
    assert labels.dtype == torch.float32 and not labels.requires_grad
    assert labels[:, :, 9, 12].tolist() == [
        [1., 1.], [1., 0.], [0., 1.], [1., 1.], [0., 0.], [0., 0.], [0., 0.],
    ]

    # The resident layout reuses the same tensor. Low toys clear both housings
    # and intersect less of the curved tire near its leading edge.
    task.hm.h[2, 7] = .025
    low = wheel_field.wheel_field_labels(poses, task)
    assert low[0, :, 9, 12].eq(1.).all() and not low[1:, :, 9, 12].any()
    assert torch.equal(low[:, 0], low[:, 1])


def test_crop_edges_no_wrap_and_empty_layout():
    task = _terrain()
    poses = torch.tensor([_pose(task, .0, -.058415, cell=(0, 0)),
                          _pose(task, .0, .058415, cell=(H-1, W-1)),
                          _pose(task, 3., 3.)])
    labels = wheel_field.wheel_field_labels(poses, task)
    assert labels[0, :, 0, 0].tolist() == [1., 0.]
    assert labels[1, :, -1, -1].tolist() == [0., 1.]
    assert not labels[0, :, -1, -1].any() and not labels[1, :, 0, 0].any()
    assert not labels[2].any()
    task.hm.h.zero_()
    assert not wheel_field.wheel_field_labels(poses, task).any()
    assert wheel_field.wheel_field_labels(poses[:0], task).shape == (0, 2, H, W)


def test_chunked_raster_matches_direct_cell_checks(monkeypatch):
    task = _terrain()
    task.hm.h[1:5, 3:11] = torch.linspace(.016, .080, 8)
    task.hm.h[-1, 1] = .036
    poses = torch.tensor([[.1, -.1, 1., 0.], [.35, .2, .8, -.6], [.7, -.3, -.6, .8]])
    monkeypatch.setattr(wheel_field, "QUERY_CHUNK", 2)
    actual = wheel_field.wheel_field_labels(poses, task)

    # Independent dense reference. At each candidate, check all terrain
    # samples against the finite cylinders, including subcell coverage.
    hm = task.hm
    i, j = hm.h.nonzero(as_tuple=True)
    z = hm.h[i, j]
    gx, gy = grid_centres("cpu").unsqueeze(-2).unbind(-1)
    for label, (px, py, c, s) in zip(actual, poses):
        dx, dy = hm.ox + i*hm.res - px, hm.oy + j*hm.res - py
        half = .5 * hm.res * (abs(c) + abs(s))
        x = ((c*dx + s*dy - gx).abs() - half).clamp_min(0.)
        y = c*dy - s*dx - gy
        d2 = x.square() + (.070 - z).clamp_min(0.).square()
        tire = (d2 <= .072001**2) & (y.abs() <= .017001 + half)
        for side, offset in enumerate((-.058415, .058415)):
            hub = (d2 <= .042001**2) & ((y - offset).abs() <= .027001 + half)
            assert torch.equal(label[side], (tire | hub).any(-1).float())
