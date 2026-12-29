"""Student layout, reset frustum and held-out reference compatibility."""
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from . import depth, vision_dr
from .distill_course import Course


@pytest.mark.parametrize("shape", ["classic", "rich"])
def test_square_contains_footprints_preserves_draws(shape):
    from t1.course import FAN_HALF_WIDTH as width, SQUARE_START, FINISH, layout

    assert FINISH - SQUARE_START == pytest.approx(2 * width)
    cell = 2 * width / 16
    for seed in range(100):
        for n in (0, 4, 16, 80, 96, 128):
            args = (seed, n, "deploy", width, shape)
            old = layout(*args)
            new = layout(*args, front_square=True)
            assert len(new) == n
            occupied = set()
            for t, before in zip(new, old):
                assert replace(t, x=before.x) == before
                i, j = int((t.x - SQUARE_START) / cell), int((t.y + width) / cell)
                assert 0 <= i < 16 and 0 <= j < 16 and (i, j) not in occupied
                occupied.add((i, j))
                # No two footprints can overlap if both stay in their own cells.
                assert SQUARE_START + cell*i < t.x - t.a < t.x + t.a < SQUARE_START + cell*(i+1)
                assert -width + cell*j < t.y - t.b < t.y + t.b < -width + cell*(j+1)


def test_level_reset_frustum_including_mount_extremes():
    from t1.course import FAN_HALF_WIDTH as width, SQUARE_START, FINISH

    corners = np.array(list(product((SQUARE_START, FINISH), (-width, width), (0., .070))))
    mount, pitch = depth.camera_pose("tof_v25")
    spec = vision_dr.describe("v25")
    dr = spec["pose_symmetric_limits"]
    tangent = np.tan(np.radians(spec["fixed_fov_deg"]) / 2)
    for start, height in product((-.45, -.95), (.40, .50)):
        assert SQUARE_START - start >= 1.15 - 1.e-6
        for signs in product((-1, 1), repeat=6):
            bias = dr["mount"] * np.array(signs[:3])
            r, p, y = (dr[k] * s for k, s in zip(("roll", "pitch", "yaw"), signs[3:]))
            rays = (corners - [start, 0., height] - mount - bias) @ depth.rotation(np, r, pitch+p, y)
            assert ((depth.NEAR < rays[:, 0]) & (rays[:, 0] < depth.FAR)).all()
            assert (np.abs(rays[:, 1:]) < rays[:, :1] * tangent).all()


def test_do_not_mix_reference_geometries():
    old = dict(toys=80)
    square = dict(old, front_square=True)
    for front in (False, True):
        c = Course.start(80, front_square=front)
        c.check_protocol(square if front else old)
        with pytest.raises(ValueError, match="layout"):
            c.check_protocol(old if front else square)


def test_play_square_in_viewer_only():
    mj = pytest.importorskip("mujoco")
    from tools.overlay import draw_front_square
    model = mj.MjModel.from_xml_string("<mujoco/>")
    scene = mj.MjvScene(model, maxgeom=16)
    draw_front_square(scene)
    assert scene.ngeom == 4 and model.ngeom == 0
    assert all(scene.geoms[i].type == mj.mjtGeom.mjGEOM_LINE for i in range(4))
