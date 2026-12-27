"""Independent wheel contacts at stair lips, beneath spheres and across rolling directions."""

import math

import pytest
import torch

from t1.course import Toy, layout
from t1.wheel_geometry import WheelGeometry


def _wheel(toys, center=(0., 0., .07), reverse=False):
    c = torch.tensor([center], dtype=torch.float64, requires_grad=True)
    axis = c.new_tensor([[0., 1., 0.]])
    forward = c.new_tensor([-1. if reverse else 1., 0., 0.])
    gaps, normals, points = WheelGeometry(toys, "cpu")(c, axis, forward)
    return c, gaps[0], normals[0], points[0]


@pytest.mark.parametrize("kind", ["box", "cylinder"])
def test_ground_and_riser_are_both_present(kind):
    wall = Toy(kind, .09, 0., .02, .02, .12, "")
    c, gaps, normals, points = _wheel([wall])
    assert gaps.tolist() == pytest.approx([0., 1., 1., 0., 1.], abs=1e-7)
    assert normals[0].tolist() == [0., 0., 1.]
    assert normals[3].tolist() == [-1., 0., 0.]
    assert points[0].tolist() == pytest.approx([0., 0., 0.])
    assert points[3].tolist() == pytest.approx([.07, 0., .07])
    grad, = torch.autograd.grad(gaps[0] + gaps[3], c)
    torch.testing.assert_close(grad[0], normals[0] + normals[3])
    _, reverse, _, _ = _wheel([wall], reverse=True)
    assert reverse.tolist() == pytest.approx([0., 1., 1., 1., 0.], abs=1e-7)


def test_multiple_surfaces_and_a_real_overhang():
    # Sphere centre is at h/2 in scene_xml. Set h independently to put its
    # underside at .18 m. Ordinary floor-mounted toys cannot create this roof.
    toys = [Toy("box", 0., 0., .025, .025, .04, ""),
            Toy("sphere", 0., 0., .02, .02, .40, ""),
            Toy("box", .09, 0., .02, .02, .17, ""),
            Toy("cylinder", -.09, 0., .02, .02, .14, "")]
    _, gaps, normals, points = _wheel(toys, center=(0., 0., .11))
    assert gaps.tolist() == pytest.approx([.04, 0., 0., 0., 0.], abs=1e-7)
    assert normals[:, 2].tolist() == [1., 1., -1., 0., 0.]
    assert points[:, 2].tolist() == pytest.approx([.04, .04, .18, .11, .11])
    _, no_roof, _, _ = _wheel(toys[:1], center=(0., 0., .11))
    assert no_roof[2] == 1.


def test_low_step_corner_and_tire_width():
    # The riser is lower than the axle. Its corner supplies an oblique normal.
    x = math.sqrt(.07**2 - .03**2)
    _, gaps, normals, _ = _wheel([Toy("box", x + .02, 0., .02, .02, .04, "")])
    assert gaps[3].abs() < 1e-7
    assert normals[3].tolist() == pytest.approx([-x / .07, 0., .03 / .07])
    # Side of the rim has half-width .015, not .07.
    _, gaps, normals, points = _wheel([Toy("sphere", 0., .045, .02, .02, .14, "")])
    assert gaps[3].item() == pytest.approx(.010, abs=1e-7)
    assert normals[3].tolist() == pytest.approx([0., -1., 0.])
    assert points[3, 1].item() == pytest.approx(.015)


def test_empty_scene_tilted_wheel_and_width_gradient():
    angle = torch.tensor(.32, requires_grad=True)
    axis = torch.stack((angle * 0, angle.cos(), angle.sin()))[None]
    center = torch.tensor([[0., 0., .1]])
    gap, _, point = WheelGeometry([], "cpu")(center, axis, torch.tensor([1., 0., 0.]))
    assert gap[0, 1:].eq(1.).all()
    torch.testing.assert_close(gap[0, 0], .1 - .07 * angle.cos() - .015 * angle.sin())
    torch.testing.assert_close(point[0, 0, 2], gap[0, 0])
    grad, = torch.autograd.grad(gap.sum(), angle)
    torch.testing.assert_close(grad, .07 * angle.sin() - .015 * angle.cos())


def test_batched_dense_scene_is_finite_and_preserves_leading_dimensions():
    scene = WheelGeometry(layout(seed=7, count=128), "cpu")
    c = torch.tensor([[1., .12, .07], [1., -.12, .07]]).repeat(3, 4, 1, 1).requires_grad_()
    axis = torch.tensor([0., 1., 0.]).expand_as(c).requires_grad_()
    f = torch.tensor([1., 0., 0.]).expand(3, 4, 3)
    gaps, normals, points = scene(c, axis, f)
    assert gaps.shape == (3, 4, 2, 5)
    assert normals.shape == points.shape == (*gaps.shape, 3)
    torch.testing.assert_close(normals.norm(dim=-1), torch.ones_like(gaps))
    assert torch.isfinite(gaps).all() and torch.isfinite(points).all()
    gradients = torch.autograd.grad(gaps.sum() + points.sum(), (c, axis))
    assert all(torch.isfinite(g).all() for g in gradients)


@pytest.mark.parametrize("kind", ["box", "capsule_y"])
def test_oriented_wm_geometry_covariant_and_differentiable(kind):
    def measure(angle):
        c, s = math.cos(angle), math.sin(angle)
        R = torch.tensor([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]], dtype=torch.float64)
        toy = Toy(kind, .09*c, .09*s, .02, .035, .04, "", yaw=angle)
        xyz = (torch.tensor([[[0., 0., .07], [.008, .003, .072]]], dtype=R.dtype) @ R.T).requires_grad_()
        gaps, normals, points = WheelGeometry([toy], "cpu")(xyz, R[:, 1].expand_as(xyz), R[:, 0][None])
        assert (gaps[..., 3].abs() < .04).all()
        grad, = torch.autograd.grad(gaps.sum(), xyz)
        return gaps, normals @ R, points @ R, grad @ R
    reference = measure(0.)
    for angle in (.71, -1.32, 2.90):
        for result, target in zip(measure(angle), reference, strict=True):
            torch.testing.assert_close(result, target, atol=1e-5, rtol=1e-4)
