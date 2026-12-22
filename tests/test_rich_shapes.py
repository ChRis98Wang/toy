"""One layout and one contact identity per toy across physics, IK and WM."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from t1.course import FAN_HALF_WIDTH, Toy, fields, layout, scene_xml
from t1.foothold_safety import footprint_safe
from t1.precision import LandingClearance
from t1.task import ToyFootprint
from t1.wheel_geometry import WheelGeometry


def test_shape_rng_does_not_move_centers_and_has_one_geom_per_toy():
    old = layout(223, 80, "deploy", FAN_HALF_WIDTH)
    new = layout(223, 80, "deploy", FAN_HALF_WIDTH, "rich")
    assert [(t.x, t.y) for t in old] == [(t.x, t.y) for t in new]
    assert new == layout(223, 80, "deploy", FAN_HALF_WIDTH, "rich")
    assert {t.kind for t in new[:9]} == {"sphere", "box", "cylinder", "capsule_x", "capsule_y", "capsule_z"}
    model = mujoco.MjModel.from_xml_string(scene_xml("<mujoco><worldbody/></mujoco>", new))
    assert model.ngeom == 81
    for i, toy in enumerate(new):
        geom = model.geom(f"toy_{i:03d}")
        np.testing.assert_allclose(geom.pos, [toy.x, toy.y, toy.h / 2])
        if "capsule" in toy.kind:
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, geom.quat)
            np.testing.assert_allclose(geom.size[0] + geom.size[1] * np.abs(rot.reshape(3,3)[:, 2]),
                                       [toy.a, toy.b, toy.h / 2], atol=1e-8)


@pytest.mark.parametrize("axis", "xyz")
def test_capsule_surface_matches_physics_and_footprint(axis):
    dims = [.02] * 3
    dims["xyz".index(axis)] = .04
    toy = Toy("capsule_" + axis, 1., 1.04, dims[0], dims[1], 2 * dims[2], "1 0 0 1")
    model = mujoco.MjModel.from_xml_string(scene_xml("<mujoco><worldbody/></mujoco>", [toy]))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    hm, _ = fields([toy], "cpu", res=.01, half_width=FAN_HALF_WIDTH)
    task = SimpleNamespace(toys=[toy], home=torch.tensor([1.]), waypoint_mode="fan", fan_fov_deg=112)
    sdf = LandingClearance(task).field
    for dx, dy in [(0., 0.), (.01, .01), (.03, 0.), (0., .03), (.03, .03)]:
        point = np.array([toy.x + dx, toy.y + dy, .5])
        distance = mujoco.mj_ray(model, data, point, np.array([0., 0., -1.]), None, 1, -1,
                                 np.array([-1], dtype=np.int32))
        expected = .5 - distance
        xy = torch.tensor(point[:2])
        assert hm.query(xy).item() == pytest.approx(expected, abs=2.e-5)
        assert (sdf.query(xy) < 0).item() == (expected > .001)
        assert ToyFootprint([toy], "cpu").contains(xy).item() == (expected > .001)
    assert sdf.query(torch.tensor([1., 1.3])).item() > .21
    # Boundary under a forefoot and the finite-width extent under a wheel.
    points = torch.tensor([[toy.x + toy.a + delta, toy.y] for delta in (.023, .025, .071, .073)])
    good = footprint_safe(task, points.expand(4, -1, 2), torch.eye(3))
    assert good.tolist() == [[False, True, True, True]] * 2 + [[False, False, False, True]] * 2


@pytest.mark.parametrize("axis", "xyz")
def test_capsule_rolling_plane_and_derivative(axis):
    dims = [.02] * 3
    dims["xyz".index(axis)] = .04
    toy = Toy("capsule_" + axis, .07 + dims[0], 0., dims[0], dims[1], 2 * dims[2], "")
    c = torch.tensor([[0., 0., toy.h / 2]], requires_grad=True)
    geometry = WheelGeometry([toy], "cpu")
    gap, normals, _ = geometry(c, torch.tensor([[0., 1., 0.]]), torch.tensor([1., 0., 0.]))
    assert gap[0, 3].item() == pytest.approx(0., abs=1.e-6)
    torch.testing.assert_close(normals[0, 3], torch.tensor([-1., 0., 0.]))
    grad, = torch.autograd.grad(gap[0, 3], c)
    torch.testing.assert_close(grad[0], normals[0, 3])
