"""Read-only deployment and playback telemetry. No viewer or simulator needed."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from . import distill_play as play
from .distill_policy import JointController, JointStudent
from .spatial_actor import install
from .test_footprint_tof import _scene


@pytest.mark.parametrize("sole", [False, True])
def test_controller_sole_semantics_and_independence(sole):
    policy = JointStudent(sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True)
    policy.enable_risk_windows()
    policy.enable_risk_field("future")
    policy.risk_field.sole = sole
    install(policy, 3.2, "full", motion_k=True)
    robot = JointController(policy, frequency=3.2)
    assert robot.foothold_safety() is None
    depth, gravity, _ = _scene(block=(.84, .16, .05))
    robot.step(time_s=0., omega=np.zeros(3), gravity=gravity, q=policy.home,
               qd=np.zeros(12), command=[1., .1, .6, .8, 18.], depth_m=depth, depth_time_s=0.)
    memory = robot.memory.clone()
    risk, observed = robot.risk_field()
    if sole:
        safety, valid = robot.foothold_safety()
        assert safety.shape == valid.shape == (32, 24)
        assert observed.any() and not observed.all()
        np.testing.assert_array_equal(valid, observed)
        np.testing.assert_allclose(safety[valid], 1. - risk[valid])
        assert np.isnan(safety[~valid]).all()
        safety.fill(0.)
        valid.fill(False)
        assert robot.foothold_safety()[1].any()
        torch.testing.assert_close(robot.memory, memory)
    else:
        assert robot.foothold_safety() is None
    robot.reset()
    assert robot.foothold_safety() is None


def test_safety_colors_and_heading():
    p = np.array([[0., .3], [1., np.nan]])
    seen = np.array([[True, False], [True, True]])
    rgb = play._safety_rgb(p, seen)
    # At top left of the display: the farthest and most leftward sample.
    assert rgb[0, 0].min() == rgb[1, 0].min()
    np.testing.assert_array_equal(rgb[0, 0], [95, 106, 122])
    np.testing.assert_array_equal(rgb[1, 0], [95, 106, 122])
    assert rgb[0, 1, 1] > rgb[0, 1, 0]
    assert rgb[1, 1, 1] < rgb[1, 1, 0]


def test_safety_panel_and_dump_are_additive(tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    texts = []
    overlay = SimpleNamespace(AQUA="cyan", AMBER="orange", MUTED="gray",
                              label=lambda d, xy, message, *args, **kw: texts.append(message))
    monkeypatch.setitem(sys.modules, "tools.overlay", overlay)
    frame = dict(raw_m=np.ones((190, 288)), policy_m=np.ones((42, 72)), age_s=.1, fresh=True)
    assert play.panel(frame).size == (612, 288)
    safety = np.full((32, 24), np.nan, np.float32)
    safety[-1, -1] = .9
    frame.update(foothold_safety=safety, foothold_observed=np.isfinite(safety))
    image = play.panel(frame)
    assert image.size == (612, 572)
    assert any("TOYS ONLY" in s for s in texts)
    assert any("reachability" in s for s in texts)
    assert image.getpixel((13, 303))[1] > image.getpixel((13, 303))[0]
    assert image.getpixel((13, 315)) == (95, 106, 122)
    path = tmp_path / "sole.npz"
    play.save_frames(path, [frame], .02)
    with np.load(path) as saved:
        np.testing.assert_equal(saved["foothold_safety"][0], safety)
        np.testing.assert_equal(saved["foothold_observed"][0], np.isfinite(safety))
