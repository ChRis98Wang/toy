"""Asset-free Isaac Lab 3.1 test of concurrent wheel/ground and wheel/riser forces."""

import pytest
import torch
import warp as wp
import mujoco_warp as mjw

pytest.importorskip("isaaclab")
from qyro_t1.lab_physics import context, SimulationContext
from t1.wheel_labels import WheelLabels


def test_two_faces_and_lane_reset():
    # Free base + 14 passive, independent hinges provide the T1 generalized velocity layout.
    hinges = "".join(
        f'<body pos="{i} 0 1"><joint/><inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/></body>'
        for i in range(14)
    )
    xml = f"""<mujoco><worldbody><geom type="plane" size="2 2 .1"/>
      <geom type="box" pos=".116 0 .09" size=".05 .1 .09"/>
      <body pos="0 0 .066"><freejoint/><geom type="cylinder" size=".07 .015" quat="1 1 0 0"/></body>
      {hinges}</worldbody></mujoco>"""
    ctx = context(xml, 2, "cpu", 0.004)
    try:
        ctx.reset()
        sim = ctx.backend_manager
        sim.data.qpos[1, 0] = -0.5
        ctx.step(render=False)
        d = sim.wp_data
        ids = wp.from_torch(torch.arange(d.contact.geom.size, dtype=torch.int32))
        raw = wp.zeros(ids.size, dtype=wp.spatial_vector, device="cpu")
        mjw.contact_force(sim.wp_model, d, ids, True, raw)
        labels = WheelLabels(torch.tensor([-1, -2, 2]), 1, 2)
        labels.sample(d, raw, 0.5)
        support, w = labels.finish_step(torch.zeros(2, 13, 3), 1)
        assert support[:, 2].all()
        assert w["wheel_toy_hit"][0, 0, 2]
        assert not w["wheel_toy_hit"][1].any()
        assert w["wheel_toy_forces"][0, 0, 2, 0] < 0
        lane = sim.data.qpos[1].clone()
        mask = torch.tensor([True, False])
        mjw.reset_data(sim.wp_model, d, wp.from_torch(mask))
        torch.testing.assert_close(sim.data.qpos[1], lane)
    finally:
        SimulationContext.clear_instance()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs NVIDIA GPU")
def test_cuda_lab_graph():
    wp.init()
    assert wp.is_cuda_available()
    xml = """<mujoco><worldbody><geom type="plane" size="2 2 .1"/>
    <body pos="0 0 .09"><freejoint/><geom type="sphere" size=".07"/></body>
    </worldbody></mujoco>"""
    stream = torch.cuda.Stream(device="cuda:0")
    with torch.cuda.device(0), torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        results = []
        for graph in (False, True):
            ctx = context(xml, 2, "cuda:0", .004, graph=graph)
            try:
                ctx.reset()
                sim = ctx.backend_manager
                sim.data.qpos[:, 2].copy_(torch.tensor([.09, .25], device="cuda:0"))
                # Feed transient flags from the same stream during replay. The
                # capture-time slot and sample must not freeze into the graph.
                flags = torch.zeros(2, dtype=torch.int32, device="cuda:0")
                source = wp.from_torch(flags)
                sim.post_step = lambda: wp.copy(sim.wp_data.overflow, source)
                for tick in range(12):
                    flags[1].fill_(int(mjw.OverflowType.EPA_HORIZON) if tick == 7 else 0)
                    ctx.step(render=False)
                    if tick == 9:
                        fatal, local = sim.check_step()
                        assert not fatal.any() and local.tolist() == [False, True]
                        assert sim.faults.history[:, 1].nonzero().flatten().tolist() == [2]
                assert not sim.check_step()[1].any()
                assert sim.faults.stats()["lab_epa_hits"] == 1
                assert sim.replays == (7 if graph else 0)
                results.append(sim.data.qpos.clone())
                stream.synchronize()
            finally:
                SimulationContext.clear_instance()
        assert results[0][0, 2] < .09 and results[0][1, 2] > .2
        torch.testing.assert_close(*results, atol=1e-5, rtol=1e-5)
