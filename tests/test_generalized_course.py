"""Cross-check teacher terrain, analytic footprints and the actual static MJCF."""
import hashlib
import math

import mujoco
import numpy as np
import pytest

from t1.course import (
    FAN_HALF_WIDTH, FINISH, HALF_WIDTH, START, UNSEEN_SHAPES, VARIED_SHAPES,
    collision_parts, fields, footprint_parts, layout, scene_shapes, scene_xml,
)


def test_v1_geometry_hashes_and_mixed_replay():
    # Fingerprints computed on the original 8998c1b teacher.
    expected = {
        "classic": "405f5e776c8b30290764297467e526b2612143a089e4a83f622c3911d77ad5b5",
        "rich": "5a0fe4093232f934ffd42bd4bea5dc0e8c2f347bc6ddfa0cc17d3307874e92bd",
    }
    for deck, sha in expected.items():
        toys = layout(2026, 96, "deploy", FAN_HALF_WIDTH, deck)
        assert hashlib.sha256(repr(toys).encode()).hexdigest() == sha
    for seed, deck in enumerate(("rich", "varied", "varied", "varied"), start=2024):
        assert scene_shapes("mixed-v2", seed) == deck
        assert scene_shapes("unseen", seed) == "unseen"
        assert layout(seed, 96, "deploy", FAN_HALF_WIDTH, "mixed-v2") == layout(
            seed, 96, "deploy", FAN_HALF_WIDTH, deck
        )


@pytest.mark.parametrize("width", [HALF_WIDTH, FAN_HALF_WIDTH])
@pytest.mark.parametrize("deck", ["varied", "unseen"])
def test_disjoint_decks_and_rotated_bounds(width, deck):
    assert set(UNSEEN_SHAPES).isdisjoint(VARIED_SHAPES)
    assert layout(2026, 0, "deploy", width, deck) == []
    toys = layout(2026, 128, "deploy", width, deck)
    assert len(toys) == 128
    assert toys == layout(2026, 128, "deploy", width, deck)
    kinds = {t.kind for t in toys}
    if deck == "varied":
        assert kinds.isdisjoint(UNSEEN_SHAPES)
        assert kinds >= {"l_shape", "t_shape", "step", "box", "sphere", "cylinder"}
    else:
        assert kinds == set(UNSEEN_SHAPES)
    assert any(not t.yaw for t in toys) and any(t.yaw for t in toys)
    assert min(t.friction for t in toys) < .6 and max(t.friction for t in toys) > 1.3
    assert all(.4 <= t.friction <= 1.5 for t in toys)

    # Reconstruct a tight AABB for each toy by unioning component projections.
    boxes = []
    for t in toys:
        bounds = []
        for p in footprint_parts([t]):
            c, s = abs(math.cos(p.yaw)), abs(math.sin(p.yaw))
            x, y = (c*p.a + s*p.b, s*p.a + c*p.b) if p.kind == "box" else (p.a, p.a)
            bounds.append((p.x-x, p.x+x, p.y-y, p.y+y))
        x0, x1, y0, y1 = zip(*bounds)
        boxes.append((min(x0), max(x1), min(y0), max(y1)))
    x0, x1, y0, y1 = np.array(boxes).T
    assert x0.min() > START and x1.max() < FINISH
    assert y0.min() > -width and y1.max() < width
    gap_x, gap_y = x0[:, None] - x1, y0[:, None] - y1
    gap = np.maximum.reduce((gap_x, gap_x.T, gap_y, gap_y.T))
    np.fill_diagonal(gap, np.inf)
    assert gap.min() >= .004 - 1e-10
    assert np.count_nonzero(gap < .005) > 0  # Some deliberately adjacent pairs.


@pytest.mark.parametrize("deck", ["varied", "unseen"])
def test_world_primitives_match_mujoco_rays_and_materials(deck):
    toys = layout(2026, 12, "deploy", FAN_HALF_WIDTH, deck)
    xml = scene_xml("<mujoco><worldbody/></mujoco>", toys, dr_profile="deploy")
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert model.ngeom == 1 + len(list(collision_parts(toys)))
    for i, t in enumerate(toys):
        for j, p in enumerate(collision_parts([t])):
            geom = model.geom(f"toy_{i:03d}" + (f"_{j}" if j else ""))
            assert geom.friction[0] == pytest.approx(t.friction)
            np.testing.assert_allclose(geom.pos, [p.x, p.y, p.h/2])

    hm, _ = fields(toys, "cpu", res=.01, half_width=FAN_HALF_WIDTH)
    direction, index = np.array([0., 0., -1.]), np.array([-1], dtype=np.int32)
    for toy_id, t in enumerate(toys):
        # Probe both raised surfaces and concave gaps. Sample nodes exactly,
        # since interpolation between nodes is not a continuous geometry test.
        i, j = round((t.x - hm.ox)/hm.res), round((t.y - hm.oy)/hm.res)
        ij = np.mgrid[i-7:i+8, j-7:j+8].reshape(2, -1)
        x, y = np.array([[hm.ox], [hm.oy]]) + ij * hm.res
        heights, same_toy = [], []
        for u, v in zip(x, y):
            distance = mujoco.mj_ray(model, data, np.array([u, v, .3]), direction, None, 1, -1, index)
            heights.append(.3 - distance)
            # Other toys may border the grid patch. Ignore their footprints.
            same_toy.append(model.geom(index[0]).name.split("_")[:2] == ["toy", f"{toy_id:03d}"])
        np.testing.assert_allclose(hm.h[tuple(ij)].numpy(), heights, atol=1e-6)
        inside = np.zeros_like(x, dtype=bool)
        for p in footprint_parts([t]):
            dx, dy = x-p.x, y-p.y
            c, s = math.cos(p.yaw), math.sin(p.yaw)
            inside |= ((abs(c*dx+s*dy) <= p.a) & (abs(c*dy-s*dx) <= p.b)
                       if p.kind == "box" else dx*dx + dy*dy <= p.a*p.a)
        np.testing.assert_array_equal(inside, same_toy)


@pytest.mark.parametrize("suite", ["varied", "unseen", "rich"])
def test_one_event_identity_per_toy_across_physical_parts(suite):
    from qyro_t1.contacts import toy_geometry_indices
    toys = layout(2026, 96, "deploy", FAN_HALF_WIDTH, suite)
    model = mujoco.MjModel.from_xml_string(scene_xml("<mujoco><worldbody/></mujoco>", toys))
    ids = toy_geometry_indices(model, toys)
    assert ids[model.geom("floor").id] == -1
    assert np.bincount(ids[ids >= 0]).tolist() == [len(t.parts) or 1 for t in toys]
    assert len(set(ids)) == 97
