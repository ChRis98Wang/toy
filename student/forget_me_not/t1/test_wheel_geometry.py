"""Static rear support labels, independent of any learned predictions."""
from types import SimpleNamespace

import pytest
import torch

from . import wheel_geometry
from .test_candidate_risk import geometry  # noqa: F401
from .wheel_geometry import wheel_clear


def _toy(x=0., height=.045, kind="box"):
    return SimpleNamespace(kind=kind, x=x, y=0., a=.005, b=.005, h=height)


@pytest.mark.parametrize("kind", ("box", "cylinder"))
def test_inboard_only_height_and_lateral_edges_after_layout_change(geometry, kind):
    points = torch.tensor([[0., y] for y in (.058415, -.058415, .090415, .091415)]).expand(1, 2, 4, 2)
    rotation = torch.eye(3)[None]
    geometry.toys = [_toy(height=.025, kind=kind)]
    assert wheel_clear(geometry, points, rotation).all()
    # Only the top changed. The last two centres straddle the padded side
    # face at 58.415 + 25 + 2 mm from the wheel, plus 5 mm of toy.
    geometry.toys = [_toy(height=.045, kind=kind)]
    clear = wheel_clear(geometry, points, rotation)
    assert clear.dtype == torch.bool
    assert clear.tolist() == [[[False, True, False, True], [True, False, True, True]]]


def test_yaw_rotates_housing_offset_and_curved_front_edge(geometry, monkeypatch):
    geometry.toys = [_toy()]
    # A 45 mm high toy reaches only ~34 mm along the padded housing.
    points = torch.tensor([[-.058415, .025], [-.058415, .043], [.058415, .025]]).expand(2, 2, 3, 2)
    rotation = torch.eye(3).repeat(2, 1, 1)
    rotation[1, :2, :2] = torch.tensor([[0., -1.], [1., 0.]])
    clear = wheel_clear(geometry, points, rotation)
    assert clear[0].all()
    assert clear[1].tolist() == [[False, True, True], [True, True, False]]
    monkeypatch.setattr(wheel_geometry, "_PAIR_LIMIT", 1)
    assert torch.equal(clear, wheel_clear(geometry, points, rotation))


def test_one_mask_combines_tire_and_housing_and_preserves_planar_guard(geometry):
    from t1.foothold_safety import footprint_safe

    geometry.toys = [_toy(), _toy(.3, .025, "cylinder"), _toy(.6, .025)]
    points = torch.tensor([[0., .058415], [.3, 0.], [.37, 0.], [.6, .058415], [.9, 0.]]).expand(1, 4, 5, 2)
    rotation = torch.eye(3)[None]
    planar = footprint_safe(geometry, points, rotation)[:, 2:]
    clear = wheel_clear(geometry, points[:, 2:], rotation)
    # The housing alone blocks the first RL candidate. The low toy strikes
    # the tread at .30 m but only the stricter planar guard rejects .37 m.
    assert planar[0, 0].tolist() == [True, False, False, True, True]
    assert clear[0].tolist() == [[False, False, True, True, True], [True, False, True, True, True]]
    assert (clear & planar)[0, 0].tolist() == [False, False, False, True, True]


def test_empty_course_rejects_nonfinite_queries(geometry):
    geometry.toys = []
    points = torch.zeros(2, 2, 49, 2)
    points[0, 0, 23, 1] = torch.nan
    rotation = torch.eye(3).repeat(2, 1, 1)
    rotation[1, 0, 0] = torch.nan
    clear = wheel_clear(geometry, points, rotation)
    assert clear.shape == (2, 2, 49)
    assert clear[0].sum() == 97 and not clear[0, 0, 23] and not clear[1].any()


def test_horizontal_capsule_end_and_low_puck():
    pytest.importorskip("warp")
    from t1.course import Toy

    task = SimpleNamespace(toys=[Toy("capsule_x", 0., 0., .047, .018, .036, ""),
                                 Toy("cylinder", .3, 0., .035, .035, .020, "")])
    points = torch.tensor([[.060, .058415], [.3, .058415]]).expand(1, 2, 2, 2)
    clear = wheel_clear(task, points, torch.eye(3)[None])
    assert clear.tolist() == [[[False, True], [True, True]]]


def test_support_rollout_only_tightens_the_affected_rear_candidates(geometry):
    from .candidate_labels import label_rollout
    from .foot_memory import touchdown_centres

    pose = torch.tensor([[[0., 0., 1., 0., 0., 0., 0.]]])
    proprio = torch.zeros(1, 1, 44)
    proprio[..., -1] = 1.
    x, y = touchdown_centres(proprio, pose[..., -3:], 3.2)[0, 0, 2].tolist()
    toy = _toy(x)
    toy.y = y - .058415
    geometry.toys = [toy]

    def labels(enabled):
        valid = torch.ones(1, 1, dtype=torch.bool)
        batch = dict(valid=valid, fresh=valid, query_pose=pose, proprio=proprio)
        label_rollout(batch, geometry, 3.2, support_only=True, wheel_risk=enabled)
        return batch["candidate_clear"][0, 0]

    original, guarded = labels(False), labels(True)
    assert guarded.shape == (4, 49) and not (guarded & ~original).any()
    assert original[2, 24] and not guarded[2, 24]
    assert torch.equal(original[[0, 1, 3]], guarded[[0, 1, 3]])
