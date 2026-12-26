"""Sensor fidelity and per-episode isolation, including the fast render path."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from .mix_i_dr import OpticalStress, SensorHistory
from .tof_reduce import FAR, RAW_SHAPE


def test_stress_episode_scope_and_missing_pixels():
    n = 1024
    s = OpticalStress(n, "cpu", 17)
    m = np.linspace(-1., 1., n, dtype=np.float32)
    p = dict(strength=np.ones(n), mount=np.repeat(m[:, None], 3, axis=1)*.003, pitch=m*3.)
    p["strength"][50:100] = 0.
    s.reset(np.ones(n, bool), p)
    assert .18 < s.selected.mean() < .32 and not s.selected[50:100].any()
    assert np.abs(p["mount"]).max() == pytest.approx(.01)
    assert p["pitch"][0] == -4.5 and p["pitch"][-1] == 4.
    before, initial = s.coefficients.clone(), s.holes.clone()
    ix = np.flatnonzero(s.selected)[:4]
    ix[1] = 51
    z = torch.ones(4, *RAW_SHAPE)
    z[:, :, 144:] = 1.4
    z[:, 1] = FAR
    raw = z.clone()
    s.apply(z, ix, torch.tensor(ix))
    assert torch.equal(z[1], raw[1])
    assert torch.isfinite(z).all() and (z[:, 1] == FAR).all()
    assert (z[0, :, 143:145] == FAR).float().mean() > .65
    assert (z[0, 5:, :100] != raw[0, 5:, :100]).float().mean() > .95
    assert not torch.equal(s.holes[ix[0]], initial[ix[0]])
    assert torch.equal(s.coefficients, before)
    initial = s.holes.clone()
    s.reset(np.arange(n) == ix[0], p)
    assert torch.equal(s.coefficients[ix[2]], before[ix[2]])
    assert torch.equal(s.holes[ix[2]], initial[ix[2]])


def test_delay_interpolation_and_partial_reset():
    n = 128
    fb = SimpleNamespace(obs_ticks=torch.zeros(n, dtype=torch.long), intensity=torch.ones(n),
                         cmd_ticks=torch.zeros(n, dtype=torch.long))
    fb.obs_ticks[-1] = 1
    legs = SimpleNamespace(n=n, device="cpu", feedback=fb, qpos=torch.zeros(n, 21),
                           qvel=torch.zeros(n, 20), actuated=torch.arange(12))
    legs.qpos[:, 3] = 1.
    s = SensorHistory(legs, 97)
    s.reset(torch.arange(n), fb)
    assert (s.lags[-1] == 0).all() and (s.lags[:-1] >= 2).all() and (s.lags <= 8).all()
    assert (s.lags[:, 0] != s.lags[:, 1]).any() and (fb.cmd_ticks == 1).any()
    s.lags[0] = torch.tensor([3., 7.])
    fb.sensed = (None, torch.eye(3).expand(n, 3, 3), None, torch.zeros(n, 3),
                 torch.zeros(n, 14), torch.zeros(n, 14))
    for tick in (3, 4):
        legs.substep = tick
        legs.qpos[:, 7:] = legs.qvel[:, 3:] = 4. * (5 - tick)
        s.record(legs)
    a, b = torch.zeros(n, 44), torch.zeros(n, 44)
    s.apply(a, legs, True)
    s.apply(b, legs, False)
    torch.testing.assert_close(a, b)
    assert (a[:, 30:] == 0).all()
    s.bounds.zero_()
    s.reset(torch.tensor([2]), fb)
    out = torch.zeros_like(a)
    s.apply(out, legs, False)
    assert out[0, 0] == 3. and out[0, 6] == 7.
    assert not out[2].any() and not out[-1].any()


@pytest.mark.parametrize("fused", [False, True])
def test_raw_exposure_reaches_policy_and_is_held(fused):
    from .distill_camera import ToyCamera
    from .vision_dr import V25_RAMP_STEPS
    n = 4
    cam = ToyCamera([], n, "cpu", 37, fused_tof=fused)
    cam.visual.episodes.light_probability = 0.
    cam.stress = OpticalStress(n, "cpu", 37)
    cam.track_exposure = cam.stationary_history = True
    pos = torch.zeros(n, 3)
    pos[:, 2] = .35
    R = torch.eye(3).expand(n, 3, 3)
    first, fresh = cam.capture(pos, R, pos * 0, np.ones(n, bool), V25_RAMP_STEPS)
    assert fresh.all() and first.shape == (n, 42, 72) and torch.isfinite(first).all()
    assert cam.stress.selected.any()
    baseline = ToyCamera([], n, "cpu", 37, fused_tof=fused)
    baseline.visual.episodes.light_probability = 0.
    baseline.track_exposure = baseline.stationary_history = True
    clean, _ = baseline.capture(pos, R, pos * 0, np.ones(n, bool), V25_RAMP_STEPS)
    assert (first[cam.stress.selected] - clean[cam.stress.selected]).abs().mean() > .001
    second, fresh = cam.capture(pos, R, pos * 0, np.zeros(n, bool), V25_RAMP_STEPS)
    assert not fresh.any() and torch.equal(first, second)


def test_teacher_greedy_and_sampled_counts_do_not_mix():
    from .distill_rollout import _terminal_totals
    done = torch.tensor([True, True, True, True])
    teacher = torch.tensor([True, False, False, False])
    policy = torch.tensor([False, False, True, True])
    info = dict(goal=done, fall=~done, outside=~done, timeout=~done, numeric_reset=~done,
                episode_toy_events=torch.tensor([0, 0, 0, 9]),
                episode_peak_toy_force_n=torch.tensor([0., 0., 200., 400.]))
    totals, full = _terminal_totals([(done, teacher, done, info)], done, policy)
    assert totals[:, 0].tolist() == [3, 1, 1, 2]
    assert totals[:, 3].tolist() == [1, 1, 1, 0]
    assert full.tolist() == [3, 3, 1, 0]
