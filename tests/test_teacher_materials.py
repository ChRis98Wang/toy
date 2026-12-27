"""Wheel WM surface matching without a private T1 asset."""

import math

import mujoco
import pytest
import torch

from t1.course import Toy, layout
from t1.wheel_geometry import WheelGeometry, toy_mu_bounds


@pytest.mark.parametrize("toy_priority", [0, 1, 2])
def test_wheel_material_mixing_matches_mujoco_contacts(toy_priority):
    # Both wheels touch the same slide material. Vary only the priorities.
    wheel_names = ("wheel1", "wheel2")
    xml = f"""<mujoco><worldbody>
    <geom name="toy_000" type="box" size=".20 .20 .02" friction=".9" priority="{toy_priority}"/>
    <body pos="-.1 0 .039"><freejoint/><geom name="wheel1" type="sphere" size=".02" friction=".6"/></body>
    <body pos=".1 0 .039"><freejoint/><geom name="wheel2" type="sphere" size=".02" friction="1.2" priority="1"/></body>
    </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert d.ncon == 2
    bounds = toy_mu_bounds(m, wheel_names)
    for name, (lo, hi) in zip(wheel_names, bounds, strict=True):
        contact, = [c for c in d.contact if m.geom(name).id in c.geom]
        assert max(lo, min(.9, hi)) == pytest.approx(contact.friction[0])


def _pose():
    c = torch.tensor([[0., 0., .07], [0., 0., .07]]).repeat(3, 2, 1, 1).requires_grad_()
    axis = torch.tensor([0., 1., 0.]).expand_as(c)
    f = torch.tensor([1., 0., 0.]).expand(3, 2, 3)
    nominal = torch.tensor([[.1, .85, .85, .85, .85], [.2, 1., 1., 1., 1.]])
    return c, axis, f, nominal


@pytest.mark.parametrize("yaw", [0., .73])
def test_sector_material_follows_discrete_surface_choice(yaw):
    # A distant wall must not win when a nearer primitive occupies the same sector.
    pieces = tuple(Toy("box", x * math.cos(yaw), x * math.sin(yaw), .02, .02, .14, "",
                       yaw=yaw, friction=mu) for x, mu in ((.15, .95), (-.09, .5), (.09, 1.4)))
    compound = Toy("test", 0., 0., .17, .02, .14, "", parts=pieces)
    geometry = WheelGeometry([compound], "cpu", mu_bounds=((.7, math.inf), (1., 1.)))
    c, axis, forward, nominal = _pose()
    rot = torch.tensor([[math.cos(yaw), math.sin(yaw), 0.], [-math.sin(yaw), math.cos(yaw), 0.], [0., 0., 1.]])
    gap, normal, point, mu = geometry(c, axis @ rot, forward @ rot, nominal_mu=nominal)
    expected = torch.tensor([[.1, .85, .85, 1.4, .7], [.2, 1., 1., 1., 1.]])
    torch.testing.assert_close(mu, expected.expand_as(gap))
    assert not mu.requires_grad
    torch.testing.assert_close(gap[..., 3:], torch.zeros_like(gap[..., 3:]), atol=1e-6, rtol=0.)
    assert torch.isfinite(torch.autograd.grad(gap.sum() + point.sum(), c)[0]).all()
    # Geometry-only callers retain the original three-return ABI.
    torch.testing.assert_close(geometry(c, axis @ rot, forward @ rot), (gap, normal, point))


@pytest.mark.parametrize("toys", [[], layout(2026, 12, "deploy", toy_shapes="rich")])
def test_legacy_and_empty_scenes_keep_nominal_coefficients(toys):
    c, axis, f, nominal = _pose()
    geometry = WheelGeometry(toys, "cpu", mu_bounds=((.7, math.inf), (1., 1.)))
    gap, normal, point, mu = geometry(c, axis, f, nominal_mu=nominal)
    assert mu is nominal
    torch.testing.assert_close((gap, normal, point), WheelGeometry(toys, "cpu")(c, axis, f))
