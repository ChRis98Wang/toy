"""Finite-state and overflow regressions, independent of the private T1 asset."""

from types import SimpleNamespace

import mujoco_warp as mjw
import pytest
import torch
import warp as wp

pytest.importorskip("isaaclab")
from qyro_t1.lab_faults import (
    EPA_EDGES, LIMITS, SUBSTEPS, SolverFaults, collision_convex, collision_flex, epa_workspace,
)


Flag = mjw.OverflowType


def test_epa_scope_restores_allocators_even_on_failed_capture(monkeypatch):
    monkeypatch.setattr(collision_convex, "MJ_MAX_EPAHORIZON", 24)
    monkeypatch.setattr(collision_flex, "MJ_MAX_EPAHORIZON", 72)
    with pytest.raises(RuntimeError, match="interrupted"):
        with epa_workspace():
            with epa_workspace():
                assert collision_convex.MJ_MAX_EPAHORIZON == EPA_EDGES
                assert collision_flex.MJ_MAX_EPAHORIZON == 72
            assert collision_convex.MJ_MAX_EPAHORIZON == EPA_EDGES
            raise RuntimeError("interrupted")
    assert collision_convex.MJ_MAX_EPAHORIZON == 24
    assert collision_flex.MJ_MAX_EPAHORIZON == 72


def test_transient_flags_unknown_codes_and_nan_do_not_leak_to_next_step():
    wp.init()
    n = 8
    data = SimpleNamespace(
        overflow=wp.zeros(n, dtype=int, device="cpu"),
        qpos=wp.zeros((n, 21), device="cpu"),
        qvel=wp.zeros((n, 20), device="cpu"),
        qacc=wp.zeros((n, 20), device="cpu"),
    )
    report = SolverFaults(data)
    bits = wp.to_torch(data.overflow)
    for tick in range(SUBSTEPS):
        bits.zero_()
        if tick == 1:
            bits[0] = LIMITS
            bits[1] = int(Flag.EPA_HORIZON)
            bits[2] = int(Flag.BADQACC | Flag.LS_ITERATIONS)
            bits[3] = int(Flag.NEFC)
            bits[4] = 1 << 22  # Future, unrecognized overflow flag.
        if tick == 3:
            bits[1] = int(Flag.BADQACC)
            wp.to_torch(data.qpos)[5, -1] = float("nan")
            wp.to_torch(data.qvel)[6, -1] = float("-inf")
            wp.to_torch(data.qacc)[7, -1] = float("inf")
        report.record()
        for array in (data.qpos, data.qvel, data.qacc):
            array.zero_()

    assert report.local.nonzero().flatten().tolist() == [1, 2, 5, 6, 7]
    assert report.fatal.nonzero().flatten().tolist() == [3, 4]
    assert report.history[1, 0] == LIMITS
    assert not report.history[4].any()
    details = report.describe(torch.tensor([1, 4, 6]))
    assert details[0]["first_substep"] == 1
    assert details[0]["bits"] == int(Flag.EPA_HORIZON | Flag.BADQACC)
    assert details[1]["bits"] == 1 << 22
    assert details[2] == dict(env=6, bits=0, flags="NONFINITE", first_substep=3)
    assert report.stats() == dict(
        lab_iterations_hits=1, lab_ls_iterations_hits=2,
        lab_epa_hits=1, lab_badqacc_hits=2, lab_nonfinite_hits=3,
    )
    for _ in range(SUBSTEPS):
        report.record()
    assert not report.local.any() and not report.fatal.any()
    assert not report.history.any() and not report.nonfinite.any()
    assert not any(report.stats().values())


def test_eager_step_records_after_callback_and_clears_sticky_bits(monkeypatch):
    from qyro_t1.lab_physics import SimulationContext, context

    xml = """<mujoco><worldbody><body pos="0 0 .2">
    <freejoint/><geom type="sphere" size=".07"/></body></worldbody></mujoco>"""
    ctx = context(xml, 2, "cpu", .004)
    try:
        ctx.reset()
        sim = ctx.backend_manager
        assert not sim.wp_model.opt.warn_overflow & LIMITS
        width = collision_convex.MJ_MAX_EPAHORIZON

        def verify_scratch(model, data):
            assert collision_convex.MJ_MAX_EPAHORIZON >= EPA_EDGES
            assert not wp.to_torch(data.overflow).any()

        def sample():
            if sim.ticks == 1:
                wp.to_torch(sim.wp_data.overflow)[1] = int(Flag.EPA_HORIZON)

        monkeypatch.setattr(mjw, "step", verify_scratch)
        monkeypatch.setattr(mjw, "forward", verify_scratch)
        sim.post_step = sample
        sim.forward()
        assert collision_convex.MJ_MAX_EPAHORIZON == width
        for _ in range(SUBSTEPS):
            ctx.step(render=False)
            assert collision_convex.MJ_MAX_EPAHORIZON == width
        fatal, local = sim.check_step()
        assert not fatal.any() and local.tolist() == [False, True]
        assert sim.faults.history[:, 1].tolist() == [0, int(Flag.EPA_HORIZON), 0, 0, 0]
    finally:
        SimulationContext.clear_instance()


def test_capture_thread_scope_and_cleanup_on_error(monkeypatch):
    import gc
    from contextlib import contextmanager

    from qyro_t1.lab_physics import ToyPhysics, ToyPhysicsCfg

    shared = SimpleNamespace(cuda_stream=21)
    sim = ToyPhysics(ToyPhysicsCfg())

    @contextmanager
    def capture(stream, capture_mode):
        assert stream is shared
        assert capture_mode == wp.CaptureMode.THREAD_LOCAL
        yield SimpleNamespace(graph=1)

    def interrupt():
        assert not gc.isenabled()
        raise RuntimeError("test capture error")

    monkeypatch.setattr(wp, "get_stream", lambda device: shared)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: shared)
    monkeypatch.setattr(wp, "ScopedCapture", capture)
    before = gc.isenabled()
    with pytest.raises(RuntimeError, match="test capture error"):
        sim.capture(interrupt)
    assert gc.isenabled() == before
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=42))
    with pytest.raises(RuntimeError, match="shared non-default"):
        sim.capture(interrupt)
