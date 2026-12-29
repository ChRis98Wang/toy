"""Network-only overlays, with scoring delayed until after the same action."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from . import distill_play as play, play_risk
from .foot_memory import TTL
from .sole_field import MAX_FRAME_TICKS, SoleEvaluator


def test_network_and_geometry_options_are_independent():
    cli = ["--toy-root", ".", "--checkpoint", "student.pt"]
    a = play.options(cli)
    assert a.network_map and a.footholds == "off"
    a = play.options(cli + ["--no-network-map", "--footholds", "all", "--pause-on-miss"])
    assert not a.network_map and a.footholds == "all" and a.require_safety_map
    with pytest.raises(SystemExit):
        play.options(cli + ["--pause-on-miss", "--headless"])


@pytest.mark.parametrize("sole", [False, True])
def test_capture_never_fabricates_safety_or_advances_policy(sole):
    p = torch.full((1, 32, 24), .8)
    mask = torch.zeros_like(p, dtype=torch.bool)
    mask[0, 0, :2] = True
    p[0, 0, 1] = torch.nan
    windows = torch.rand(1, 4, 4, 2)
    m = SimpleNamespace(risk_field=SimpleNamespace(sole=sole, path_footholds=False),
                        risk_field_map=lambda state: (p, mask),
                        future_risk=SimpleNamespace(windows=True),
                        window_probabilities=lambda state: windows,
                        risk_probabilities=lambda state: windows[:, 2])
    frame = {}
    play_risk.capture(m, None, frame)
    p.zero_()
    mask.zero_()
    windows.zero_()
    np.testing.assert_allclose(frame["future_prob"], frame["future_windows"][2])
    assert frame["future_prob"].sum() > 0
    assert ("foothold_safety" in frame) == sole
    if sole:
        assert np.isnan(frame["foothold_safety"][0, 1:]).all()
    xy, green, _, res = play_risk.project(frame, np.array([1., 2., 0., 1., 0., 0., 0.]))
    np.testing.assert_allclose(xy, [[.66, 1.54]])
    np.testing.assert_allclose(green, [.2], atol=1.e-6)
    assert res == .04
    empty = {}
    play_risk.capture(SimpleNamespace(), None, empty)
    assert not empty


def test_delivery_pose_is_inverted_once_and_expired_cells_are_hidden():
    grid = np.full((64, 48), np.nan)
    grid[18, 24] = .1  # (+1 cm, +1 cm) in the source crop
    pose = np.array([.10, -.02, np.pi/2., .08])
    f = dict(foothold_safety=grid, foothold_observed=np.isfinite(grid), risk_field_pose=pose)
    root = np.array([1., 2., .4, 1., 0., 0., 0.])
    xy, green, rot, res = play_risk.project(f, root)
    np.testing.assert_allclose(xy, [[1.03, 2.09]])
    np.testing.assert_allclose(rot[:2, :2], [[0., 1.], [-1., 0.]], atol=1.e-7)
    assert green[0] == .1 and res == .02
    pose[-1] = TTL
    assert not len(play_risk.project(f, root)[0])
    assert f["foothold_observed"].sum() == 1


def test_draw_only_visible_network_cells_and_preserve_scene_budget():
    mj = pytest.importorskip("mujoco")
    scene = mj.MjvScene(mj.MjModel.from_xml_string("<mujoco/>"), maxgeom=1)
    mask = np.zeros((32, 24), bool)
    mask[0, :2] = True
    prob = np.zeros_like(mask, float)
    prob[0, 1] = 1.
    frame = dict(risk_field_prob=prob, risk_field_obs=mask)
    pos = np.array([0., 0., 0., 1., 0., 0., 0.])
    legend = play_risk.draw(scene, frame, pos, play._safety_rgb)
    assert scene.ngeom == 1 and "1/2" in legend and "score only" in legend
    np.testing.assert_allclose(scene.geoms[0].pos[:2], [-.34, -.42])
    assert scene.geoms[0].rgba[0] > scene.geoms[0].rgba[1]
    play_risk.draw(scene, frame, pos, play._safety_rgb)
    assert scene.ngeom == 1


def sample(fresh, touchdown, *, fine=True, done=False):
    h, w = (64, 48) if fine else (32, 24)
    prob = torch.full((1, h, w), .03 if fresh else .99)
    seen = torch.ones_like(prob, dtype=torch.bool)
    seen[0, :, :w//2] = False
    row = dict(fresh=torch.tensor([fresh]), issued_field_prob=prob, issued_field_obs=seen,
               issued_field_pose=torch.tensor([[1., 2., 0., 1.]] if fresh else [[.2, .3, 1., 0.]]),
               done=torch.tensor([done]))
    # Body heading +90. Third landing is unobserved and fourth outside the map.
    xy = torch.tensor([[[.89, 2.11], [.89, 2.21], [1.1, 2.11], [.89, 5.]]])
    info = dict(sole_xy=xy, sole_surface_peak_n=torch.full((1, 4), 120. if touchdown else 0.),
                sole_toy_peak_n=torch.tensor([[.501, .5, 75., 80.]]) * float(touchdown),
                numeric_reset=torch.tensor([False]))
    return row, info


@pytest.mark.parametrize("fine", [False, True])
def test_live_check_uses_same_observed_first_touches_as_eval(fine):
    lanes = torch.ones(1, dtype=torch.bool)
    viewer, official = play_risk.LandingCheck(lanes), SoleEvaluator(lanes)
    for t in range(3):
        row, info = sample(t == 0, t > 0, fine=fine, done=t == 2)
        official.record(row, info, lanes, row["done"])
        dump = {}
        assert viewer.record(row, info, t, dump) == (t == 1)
        if t == 1:
            assert dump["landing_scored"].tolist() == [True, True, False, False]
            assert dump["landing_hit"].tolist() == [True, False, False, False]
            assert dump["landing_map_tick"].tolist() == [0, 0, -1, -1]
            np.testing.assert_allclose(dump["landing_safety"][:2], [.97, .97])
            assert np.isnan(dump["landing_safety"][2:]).all()
    report = viewer.report()
    assert report.pop("safety_bins")[-1]["toy_hits"] == 1
    assert report == official.report() and report["sole_field_count"] == 2
    assert report["sole_field_aligned_count"] == 3
    assert viewer.last["source_tick"] == 0 and viewer.last["leg"] == "FL"
    assert viewer.last["field"][viewer.last["cell"]] == pytest.approx(.97)
    assert report["sole_field_brier"] == pytest.approx((.97**2 + .03**2) / 2)


def test_no_contact_credit_across_reset_or_expired_frames():
    v = play_risk.LandingCheck(torch.ones(1, dtype=torch.bool))
    for i in range(MAX_FRAME_TICKS+1):
        v.record(*sample(i == 0, i == MAX_FRAME_TICKS), i)
    assert v.reader.report()["sole_field_count"] == 0
    v.record(*sample(True, False, done=True), 11)
    v.record(*sample(False, True), 12)
    assert v.reader.report()["sole_field_count"] == 0
    v.record(*sample(True, False), 13)
    assert v.record(*sample(False, True, done=True), 14)
    assert v.reader.report()["sole_field_count"] == 2


def test_pause_reuses_delivery_frame_after_a_terminal_miss(monkeypatch):
    from collections import deque
    pytest.importorskip("mujoco")
    pytest.importorskip("PIL")
    v = play_risk.LandingCheck(torch.ones(1, dtype=torch.bool))
    v.record(*sample(True, False), 0)
    assert v.record(*sample(False, True, done=True), 1)
    frame = dict(raw_m=np.ones((190, 288)), policy_m=np.ones((42, 72)), age_s=.1, fresh=False,
                 foothold_safety=np.full((64, 48), .01), foothold_observed=np.ones((64, 48), bool))
    keys, images, labels = deque([32]), [], []
    window = SimpleNamespace(viewport=SimpleNamespace(width=1280, height=810),
                             is_running=lambda: True, sync=lambda: None,
                             set_texts=labels.extend, set_images=images.append)
    play._review_miss(window, frame, v, keys)
    assert not keys and len(images) == 1
    assert "FL predicted 97.0%" in labels[0][2]
    assert v.reader.report()["sole_field_count"] == 2
