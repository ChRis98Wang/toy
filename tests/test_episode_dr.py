"""DR summaries must describe the ending episode, including partial lane resets."""
import json

import pytest
import torch

from qyro_t1.episode_log import record_episodes
from t1.physics_context import PHYSICS_DIM


def _record(tmp_path, **batch):
    done = torch.tensor([[True, False], [False, True], [True, False]])
    info = {key: torch.zeros_like(done, dtype=torch.float32) for key in (
        "toy_events", "toy_contact_s", "toy_collision_cost", "target_blocked", "fall",
        "outside", "timeout", "episode_steps", "episode_dx_m", "episode_toy_events",
        "episode_unique_toys", "episode_toy_contact_s", "episode_peak_toy_force_n",
        "episode_mean_event_peak_n", "episode_toy_impulse_ns",
    )}
    info.update(goal=done, episode_toy_mask=torch.zeros(3, 2, 8, dtype=torch.bool))
    return record_episodes(tmp_path, dict(batch, done=done), info, iteration=1, seed=10,
                           toys=8, stage="continue-8", limit_n=.5, gait="cat-smooth")


def test_pre_reset_dr_logged_by_lane_and_tick(tmp_path):
    context = torch.zeros(3, 2, PHYSICS_DIM)
    context[0, 0, :12] = 80
    context[1, 1, :12] = 78
    context[2, 0, :12] = 90
    context[0, 0, 12:24] = 4
    context[0, 0, 24:36:2] = -.008
    wheel = torch.zeros(3, 2, 4)
    wheel[0, 0] = torch.tensor([1.1, .95, .32, .0006])
    metrics, rows = _record(
        tmp_path, dr_physics=context, wheel_params=wheel,
        dr_delay=torch.tensor([[.4, 0.], [0., .8], [1., 0.]])[..., None],
        dr_obs_delay=torch.tensor([[True, False], [False, False], [False, False]]),
        dr_intensity=torch.tensor([[.2, 0.], [0., 1.], [1., 0.]]),
    )
    assert metrics["episodes_completed"] == 3
    assert [row["dr"]["kp_mean"] for row in rows] == [80, 78, 90]
    assert [row["dr"]["command_delay_ms"] for row in rows] == [8, 16, 20]
    assert rows[0]["dr"] == pytest.approx(dict(
        intensity=.2, command_delay_ms=8, observation_delay_ms=20, floor_mu=.32,
        floor_rolling_lever_mm=.6, rl_inertia_ratio=1.1, rr_inertia_ratio=.95,
        kp_mean=80, kd_mean=4, pd_offset_abs_mean_rad=.004,
    ))
    assert [json.loads(s) for s in (tmp_path / "episodes.jsonl").read_text().splitlines()] == rows


def test_missing_context_and_nonfinite_diagnostics(tmp_path):
    metrics, rows = _record(tmp_path)
    assert all("dr" not in row for row in rows)
    delays = torch.zeros(3, 2)
    delays[0, 0] = float("nan")
    summary, rows = _record(tmp_path, dr_delay=delays)
    assert summary == metrics
    assert rows[0]["dr"] == {"command_delay_ms": None}
    assert rows[1]["dr"] == {"command_delay_ms": 0}
