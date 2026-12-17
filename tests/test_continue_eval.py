"""Episode scoring across repeated solver contacts and automatic resets."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

from t1.task import TROT_CLEARANCE
from tools import strict


def test_continue_eval_preserves_first_hit_and_distinguishes_goals(monkeypatch, tmp_path):
    class TwoHitsThenFinish(ManagerBasedRlEnv):
        """Solve real FR and FL impacts in successive intervals on lane zero."""

        def reset(self):
            self.turn = 0
            return super().reset()

        def step(self, action):
            legs = self.action_manager.get_term("legs")
            legs.qpos[:] = legs.initial
            legs.qvel.zero_()
            if self.turn < 2:
                toy = legs.task.toys[self.turn]
                sole = legs.task.feet(legs.state())[0, 1 - self.turn]
                legs.qpos[0, :2] += torch.tensor([toy.x, toy.y]) - sole[:2]
                legs.qpos[0, 2] += toy.h - sole[2] - (0.008 + 0.004 * self.turn)
            else:
                legs.qpos[:, 0] = 3.3
            self.turn += 1
            self.sim.forward()
            return super().step(action)

    monkeypatch.setattr(strict, "ManagerBasedRlEnv", TwoHitsThenFinish)
    args = SimpleNamespace(
        device="cpu", toys=2, limit_n=0.5, checkpoint=[], dr_profile="off", guidance=False, reference=True, steps=4,
    )
    original, _ = list(strict.evaluate(args, seed=101))
    assert original["reason"] == "toy_termination" and original["steps"] == 1
    args.continue_on_contact = True
    plain = list(strict.evaluate(args, seed=101))
    args.trace_dir = tmp_path
    hit, clean = list(strict.evaluate(args, seed=101))
    assert plain == [
        {k: v for k, v in row.items() if k not in ("trace_file", "pre_event")} for row in (hit, clean)
    ]
    assert hit["steps"] == clean["steps"] == 3
    assert hit["outcome"] == "contact_goal" and hit["contact_goal"] and not hit["clean_goal"]
    assert clean["outcome"] == "clean_goal" and clean["clean_goal"] and not clean["contact_goal"]
    assert clean["unique_toys"] == clean["toy_events"] == clean["toy_contact_s"] == 0
    assert clean["mean_event_peak_n"] is None and clean["first_toy"] is None
    assert hit["unique_toys"] == 2 and hit["toy_events"] >= 2
    assert hit["toy_ids"] == ["toy_000", "toy_001"] and clean["toy_ids"] == []
    assert hit["first_toy"] == "toy_000" and hit["first_body"] == "FR-foot"
    for key in ("first_time_s", "first_force_n", "first_distance_m", "first_substep", "clock_stance"):
        assert hit[key] == original[key]
    with np.load(tmp_path / hit["trace_file"]) as z:
        assert not z["toy_termination"].any()
        assert z["toy_events"][0] and z["toy_events"][1]
        assert (z["toy_collision_cost"][:2] > 0).all() and z["toy_collision_cost"][-1] == 0
        assert z["toy_events"].sum() == hit["toy_events"]
        assert z["peak_toy_force_n"].max() == hit["peak_force_n"]
        assert z["toy_impulse_ns"].sum() == pytest.approx(hit["toy_impulse_ns"])
        assert z["toy_contact_s"].sum() == pytest.approx(hit["toy_contact_s"])
        assert z["toy_event_peak_delta_n"].sum() / hit["toy_events"] == pytest.approx(hit["mean_event_peak_n"])
    all_phases, phase_zero, phase_half = strict._summary_groups([hit, clean])
    assert all_phases["goals"] == 2 and all_phases["goal_rate"] == 1
    assert all_phases["rear_width_cm"] == pytest.approx((hit["rear_width_cm"] + clean["rear_width_cm"]) / 2)
    soft = dict(hit, toy_events=2, peak_force_n=60.)
    hard = dict(hit, toy_events=2, peak_force_n=60.01)
    many = dict(hit, toy_events=3, peak_force_n=40.)
    assert strict._contact_summary([soft, hard, many, clean])["gentle_goal_rate"] == .5
    assert all_phases["clean_goals"] == all_phases["contact_goals"] == 1
    assert all_phases["clean_goal_rate"] == all_phases["contact_goal_rate"] == 0.5
    assert all_phases["episodes_with_contact"] == 1
    assert all_phases["mean_unique_toys"] == 1
    assert all_phases["mean_event_peak_n"] == pytest.approx(hit["mean_event_peak_n"])
    assert phase_zero["clean_goals"] == 0 and phase_half["mean_event_peak_n"] is None
    # Event peaks are weighted by contact count, not by episodes.
    extra = dict(hit, toy_events=1, mean_event_peak_n=1.0, dx_m=-hit["dx_m"])
    weighted = strict._contact_summary([hit, extra])
    expected = (hit["mean_event_peak_n"] * hit["toy_events"] + 1) / (hit["toy_events"] + 1)
    assert weighted["mean_event_peak_n"] == pytest.approx(expected)
    assert weighted["events_per_net_m"] is None


def test_contact_eval_cli_empty_course(monkeypatch, tmp_path):
    output = tmp_path / "empty.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "strict", "eval", "--reference", "--continue-on-contact", "--toys", "0", "--steps", "2",
        "--seeds", "101", "--output", str(output), "--no-trace",
    ])
    strict.main()
    report = json.loads((tmp_path / "empty-summary.json").read_text())
    assert report["continue_on_contact"]
    assert all(r["reason"] == "timeout" and r["toy_events"] == 0 and r["toy_ids"] == []
               for r in map(json.loads, output.read_text().splitlines()))
    group = report["groups"][0]
    assert group["goal_rate"] == group["clean_goal_rate"] == group["contact_goal_rate"] == 0
    assert group["mean_toy_contact_s"] == group["max_peak_force_n"] == 0
    assert group["gentle_goal_rate"] == 0


def test_resume_requires_matching_contact_mode(monkeypatch, tmp_path):
    ck = dict(record=dict(reward_profile=TROT_CLEARANCE), toy_limit_n=0.5)
    monkeypatch.setattr(strict, "load", lambda _: ck)
    argv = ["strict", "train", "--out", str(tmp_path), "--resume", "model.pt"]
    monkeypatch.setattr(sys, "argv", [*argv, "--continue-on-contact"])
    with pytest.raises(ValueError, match="continue-on-contact"):
        strict.main()
    ck["continue_on_contact"] = True
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="continue-on-contact"):
        strict.main()
    monkeypatch.setattr(sys, "argv", [*argv, "--continue-on-contact", "--limit-n", "1"])
    with pytest.raises(ValueError, match="limit-n"):
        strict.main()
    monkeypatch.setattr(sys, "argv", [*argv, "--continue-on-contact", "--reward-profile", "legacy"])
    with pytest.raises(ValueError, match="trot-clearance"):
        strict.main()
    monkeypatch.setattr(sys, "argv", [*argv, "--continue-on-contact"])
    ck["record"]["forward_start"] = True  # Older running course, different critic targets.
    with pytest.raises(ValueError, match="Older reward"):
        strict.main()


def test_contact_training_preserves_previous_episode_log(monkeypatch, tmp_path):
    log = tmp_path / "episodes.jsonl"
    log.write_text("keep")
    monkeypatch.setattr(sys, "argv", ["strict", "train", "--continue-on-contact", "--out", str(tmp_path)])
    with pytest.raises(FileExistsError, match="new --out"):
        strict.main()
    assert log.read_text() == "keep"
