"""Pre-reset episode summaries across multiple lanes and collection windows."""

import json

import pytest
import torch

from qyro_t1.episode_log import record_episodes


def _rollout():
    info = {k: torch.zeros(3, 2, dtype=torch.bool) for k in (
        "target_blocked", "fall", "outside", "goal", "timeout",
    )}
    for k in ("toy_events", "episode_steps", "episode_toy_events", "episode_unique_toys"):
        info[k] = torch.zeros(3, 2, dtype=torch.long)
    for k in (
        "toy_contact_s", "toy_collision_cost", "episode_dx_m", "episode_toy_contact_s",
        "episode_peak_toy_force_n", "episode_mean_event_peak_n", "episode_toy_impulse_ns",
    ):
        info[k] = torch.zeros(3, 2)
    info["episode_toy_mask"] = torch.zeros(3, 2, 16, dtype=torch.bool)
    return {"done": torch.zeros(3, 2, dtype=torch.bool)}, info


def _record(out, batch, info, iteration=1):
    return record_episodes(out, batch, info, iteration=iteration, seed=2001, toys=16,
                           stage="continue-16", limit_n=0.5, gait="cat")


def test_ongoing_contacts_count_now_but_episode_counts_only_on_completion(tmp_path):
    batch, info = _rollout()
    info["toy_events"][0, 0] = 2
    info["toy_contact_s"][0, 0] = 0.012
    info["toy_collision_cost"][0, 0] = 6
    metrics, rows = _record(tmp_path, batch, info)
    assert not rows and metrics["episodes_completed"] == 0
    assert metrics["toy_events"] == 2
    assert metrics["toy_contact_s"] == pytest.approx(0.012)
    assert metrics["toy_collision_cost"] == 1
    assert metrics["episode_mean_toy_events"] is None
    assert metrics["episode_clean_goal_rate"] is None
    assert metrics["episode_events_per_net_m"] is None
    json.dumps(metrics, allow_nan=False)

    batch, info = _rollout()
    batch["done"][0] = True
    batch["done"][2, 0] = True
    info["goal"][0] = info["timeout"][0] = True
    info["fall"][2, 0] = True
    info["episode_steps"][0] = 41
    info["episode_steps"][2, 0] = 2
    info["episode_dx_m"][0] = 3
    info["episode_dx_m"][2, 0] = -0.5
    info["episode_toy_events"][0, 0] = 2
    info["episode_toy_mask"][0, 0, 9] = True
    info["episode_unique_toys"][0, 0] = 1
    info["episode_toy_contact_s"][0, 0] = 0.012
    info["episode_peak_toy_force_n"][0, 0] = 30
    info["episode_mean_event_peak_n"][0, 0] = 20
    info["episode_toy_impulse_ns"][0, 0] = 0.2
    info["toy_events"][2, 0] = info["episode_toy_events"][2, 0] = 1
    info["episode_toy_mask"][2, 0, 7] = True
    info["episode_unique_toys"][2, 0] = 1
    info["episode_peak_toy_force_n"][2, 0] = info["episode_mean_event_peak_n"][2, 0] = 5
    metrics, rows = _record(tmp_path, batch, info, iteration=2)
    assert metrics["episodes_completed"] == 3 and metrics["toy_events"] == 1
    assert metrics["episode_mean_toy_events"] == 1
    assert metrics["episode_events_per_net_m"] == pytest.approx(3 / 5.5)
    assert metrics["episode_mean_event_peak_n"] == 15
    assert metrics["episode_mean_peak_force_n"] == pytest.approx(35 / 3)
    assert metrics["episode_goal_rate"] == pytest.approx(2 / 3)
    assert metrics["episode_clean_goal_rate"] == metrics["episode_contact_goal_rate"] == 1 / 3
    assert all(r["gait"] == "cat" for r in rows)
    assert [r["reason"] for r in rows] == ["goal", "goal", "fall"]
    assert [r["toy_ids"] for r in rows] == [["toy_009"], [], ["toy_007"]]
    assert rows[0]["contact_goal"] and rows[0]["steps"] == 41
    assert rows[1]["clean_goal"] and rows[1]["mean_event_peak_n"] is None
    assert rows[2]["env_id"] == 0 and rows[2]["rollout_step"] == 3

    batch, info = _rollout()
    batch["done"][1, 1] = info["timeout"][1, 1] = True
    info["episode_steps"][1, 1] = 900
    metrics, last = _record(tmp_path, batch, info, iteration=3)
    assert last[0]["reason"] == "timeout" and not last[0]["clean_goal"]
    assert metrics["episode_mean_event_peak_n"] is None
    assert metrics["episode_events_per_net_m"] is None
    with (tmp_path / "episodes.jsonl").open() as stream:
        assert [json.loads(line) for line in stream] == rows + last
