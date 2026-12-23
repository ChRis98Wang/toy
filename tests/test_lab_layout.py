"""Fresh-field equivalence, MJWarp contacts, and physics graph reuse."""

from dataclasses import replace
from types import SimpleNamespace

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import torch
import warp as wp

from qyro_t1.lab_layout import install_layout, pool_layout
from t1.course import Toy, layout, scene_xml


_ROBOT = """<mujoco><worldbody><body pos=".5 0 .067"><freejoint/>
    <geom name="probe" type="sphere" size=".03"/></body></worldbody></mujoco>"""


def _model(toys):
    return mujoco.MjModel.from_xml_string(scene_xml(_ROBOT, toys))


def _scene(shapes="rich"):
    m = _model(pool_layout([], shapes))
    return SimpleNamespace(mj_model=m, mj_data=mujoco.MjData(m), wp_model=mjw.put_model(m),
                           wp_data=mjw.make_data(m, nworld=2))


def test_pool_topology_and_capacity():
    empty = pool_layout([], "rich")
    assert len(empty) == 81
    for count in range(81):
        toys = layout(100 + count, count, toy_shapes="rich")
        slots = pool_layout(toys, "rich")
        assert [t.kind for t in slots] == [t.kind for t in empty]
        assert set(t for t in slots if t.x >= 0) == set(toys)
    with pytest.raises(ValueError, match="rich"):
        pool_layout([], "unknown")
    with pytest.raises(ValueError, match="slot"):
        pool_layout([empty[50]] * 10, "rich")


def test_classic_handles_sampling_with_replacement():
    slots = pool_layout([], "classic")
    assert len(slots) == 240
    for i in (0, 80, 160):
        packed = pool_layout([slots[i]] * 80, "classic")
        assert all(t == slots[i] for t in packed[i:i + 80])
    with pytest.raises(ValueError, match="80"):
        pool_layout([slots[0]] * 81, "classic")


@pytest.mark.parametrize("shapes", ("rich", "classic"))
def test_inplace_shapes_match_fresh_layout(shapes):
    with wp.ScopedDevice("cpu"):
        sim = _scene(shapes)
        names = ("geom_pos", "geom_quat", "geom_size", "geom_aabb", "geom_rbound", "geom_rgba")
        arrays = [(sim.wp_model, k) for k in names + ("geom_type",)]
        arrays += [(sim.wp_data, k) for k in ("geom_xpos", "geom_xquat", "qpos")]
        pointers = [getattr(obj, k).ptr for obj, k in arrays]
        types = sim.mj_model.geom_type.copy()
        for seed, count in enumerate((80, 4, 32, 80)):
            toys = layout(seed, count, toy_shapes=shapes)
            fresh = _model(toys)
            ids = install_layout(sim, toys, shapes)
            assert len(set(ids)) == count
            assert pointers == [getattr(obj, k).ptr for obj, k in arrays]
            np.testing.assert_array_equal(types, sim.mj_model.geom_type)
            for name in names:
                expected = getattr(fresh, name)[1:count + 1]
                np.testing.assert_allclose(getattr(sim.mj_model, name)[ids], expected)
                actual = getattr(sim.wp_model, name).numpy()[0, ids]
                np.testing.assert_allclose(actual.reshape(expected.shape), expected, atol=1e-7)
            for lane in range(2):
                np.testing.assert_allclose(sim.wp_data.geom_xpos.numpy()[lane, ids], fresh.geom_pos[1:-1])
                np.testing.assert_allclose(sim.wp_data.geom_xquat.numpy()[lane, ids], fresh.geom_quat[1:-1])


def test_welded_contact_moves_in_both_worlds():
    with wp.ScopedDevice("cpu"):
        sim = _scene()
        box = Toy("box", .5, 0., .04, .04, .04, "1 1 1 1")
        for toys, expected in (([box], 1), ([replace(box, x=2.)], 0), ([box], 1), ([], 0)):
            ids = install_layout(sim, toys, "rich")
            mujoco.mj_forward(sim.mj_model, sim.mj_data)
            assert sim.mj_data.ncon == expected
            mjw.reset_data(sim.wp_model, sim.wp_data)
            mjw.fwd_kinematics(sim.wp_model, sim.wp_data)
            mjw.collision(sim.wp_model, sim.wp_data)
            assert sim.wp_data.nacon.numpy()[0] == 2 * expected
            if expected:
                assert all(ids[0] in pair for pair in sim.wp_data.contact.geom.numpy()[:2])


def _check_lab_layout_switch(device, graph):
    pytest.importorskip("isaaclab")
    from qyro_t1.lab_env import LaneReset
    from qyro_t1.lab_physics import SimulationContext, context

    xml = scene_xml(_ROBOT, pool_layout([], "rich"))
    ctx = context(xml, 2, device, .004, graph=graph)
    try:
        ctx.reset()
        sim = ctx.backend_manager
        reset = LaneReset(sim, enabled=graph, dynamics=True)
        mask = torch.tensor([True, False], device=device)
        for _ in range(sim.graph_warmup_ticks + 1):
            ctx.step(render=False)
        reset(mask)
        reset(mask)
        physics_graph, reset_graph = sim.graph, reset.graph
        if graph:
            assert physics_graph is not None and reset_graph is not None
        box = Toy("box", .5, 0., .04, .04, .04, "1 1 1 1")
        ball = Toy("sphere", .5, 0., .02, .02, .04, "1 1 1 1")
        # Only the x-oriented rounded tip reaches the probe at (.5, 0, .067).
        x_bar = Toy("capsule_x", .537, 0., .045, .02, .04, "1 1 1 1")
        y_bar = replace(x_bar, kind="capsule_y", a=.02, b=.045)
        changes = [([box], 0), ([replace(box, h=.02)], None), ([ball], 0),
                   ([replace(ball, x=2.), box], 1), ([x_bar], 0), ([y_bar], None), ([], None)]
        for toys, hit in changes:
            ids = install_layout(sim, toys, "rich")
            sim.reset()
            mjw.set_const(sim.wp_model, sim.wp_data, restore=False)
            reset(mask)
            ctx.step(render=False)
            assert sim.graph is physics_graph and reset.graph is reset_graph
            n = wp.to_torch(sim.wp_data.nacon)[0].item()
            assert n == (0 if hit is None else 2)
            if n:
                pairs = wp.to_torch(sim.wp_data.contact.geom)[:n]
                assert (pairs == ids[hit]).any(dim=1).all().item()
                assert sorted(wp.to_torch(sim.wp_data.contact.worldid)[:n].tolist()) == [0, 1]
        if graph:
            assert sim.replays >= 1 + len(changes)
            assert reset.replays == 1 + len(changes)
    finally:
        wp.synchronize_device(device)
        SimulationContext.clear_instance()


def test_lab_full_and_lane_reset():
    wp.init()
    with wp.ScopedDevice("cpu"):
        _check_lab_layout_switch("cpu", False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs NVIDIA GPU")
def test_cuda_reuse_captured_solver_and_lane_reset_on_new_layouts():
    wp.init()
    stream = torch.cuda.Stream(device="cuda:0")
    with torch.cuda.device(0), torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        _check_lab_layout_switch("cuda:0", True)
