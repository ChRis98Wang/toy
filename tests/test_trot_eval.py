"""Regression checks for paired strict evaluation of the Trot controller."""

from types import SimpleNamespace

import pytest

from qyro_t1.registry import KD, TASK
from t1.gait import gait_settings
from t1.task import TROT_CLEARANCE
from tools import strict


def test_first_contacts_and_pooled_speed_by_phase():
    def row(phase, body, stance, t, x, steps):
        return dict(
            toys=64, controller_index=1, controller_mode="policy", controller="test.pt@1",
            checkpoint_index=0, phase=phase, x_m=x, steps=steps, field_landings=0, precise=0,
            reason="toy_termination" if body else "timeout", first_distance_m=None,
            first_body=body, first_time_s=t, clock_stance=stance,
        )

    episodes = [
        row(0.0, "FL-foot", False, 0.0, 0.01, 1),
        row(0.0, "FR-foot", True, 0.58, 0.22, 30),
        row(0.0, "FR-shank", False, 0.38, 0.12, 20),
        row(0.0, "RL-shank", False, 0.18, 0.05, 10),
        row(0.0, "FR-foot", None, 0.28, 0.10, 15),
        row(0.5, None, None, None, -0.02, 124),
    ]
    groups = {r["phase"]: r for r in strict._summary_groups(episodes)}
    result = groups["all"]
    assert result["total_time_s"] == pytest.approx(4)
    assert result["forward_mps"] == pytest.approx(0.48 / 4)
    assert result["first_time_count"] == 5
    assert result["mean_first_time_s"] == pytest.approx(1.42 / 5)
    assert result["front_foot_first_count"] == 3
    assert result["front_shank_first_count"] == 1
    assert result["front_foot_clock_known_count"] == 2
    assert result["front_foot_clock_swing_count"] == 1
    assert groups[0.0]["front_foot_clock_swing_by_leg"] == {"FL": 1}
    assert result["first_leg_counts"] == {"FL": 1, "FR": 3, "RL": 1}
    assert groups[0.5]["first_time_count"] == groups[0.5]["front_foot_first_count"] == 0
    assert groups[0.5]["mean_first_time_s"] is None


def test_trot_clearance_rejects_cat_before_simulation(tmp_path, monkeypatch):
    args = SimpleNamespace(
        gait="cat", reward_profile=TROT_CLEARANCE, resume=None, out=tmp_path, checkpoint=[],
    )
    with pytest.raises(ValueError, match="--gait trot"):
        strict.train(args)
    args.gait = None
    args.checkpoint = ["cat.pt"]
    monkeypatch.setattr(strict, "load", lambda _: dict(task=gait_settings("cat"), wheel_kd=KD))
    with pytest.raises(ValueError, match="--gait trot"):
        list(strict.evaluate(args, 101))
    assert strict._strict_gait(args, []) == "trot"
    assert strict._strict_gait(args, [dict(task=TASK, wheel_kd=KD)]) == "trot"
