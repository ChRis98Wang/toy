"""Geometry and support diagnostics use actual post-step contacts and clock windows."""

from types import SimpleNamespace

import pytest
import torch

from t1.gait_cost import TrainingSchedule
from t1.train import gait_statistics, statistics
from tools import strict


def test_heading_frame_and_cat_handoff_with_missing_leg():
    phase = torch.zeros(2, 1)
    stance = torch.tensor([[[True, True, False, True]], [[True, True, True, True]]])
    loaded = torch.tensor([[[True, True, False, True]], [[True, False, False, True]]])
    task = SimpleNamespace(
        schedule=TrainingSchedule.for_update(1),
        gait=SimpleNamespace(clock=lambda u: (stance, None, None)),
        advance=lambda u: u, feet=lambda state: state[3],
    )
    p = torch.tensor([1., -.2, .38]).expand(2, 1, -1)
    R = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]).expand(2, 1, 3, 3)
    local = torch.tensor([[.18, .16, 0.], [.18, -.16, 0.],
                          [-.18, .13, 0.], [-.18, -.13, 0.]]).repeat(2, 1, 1, 1)
    local[1, 0, 2, 1] += .10
    feet = p[..., None, :] + local @ R.transpose(-1, -2)
    batch = dict(next_s=(p, R, torch.zeros_like(p), feet), phase=phase, next_contact=loaded, reward=phase)
    empty = torch.zeros_like(loaded)
    info = dict(touchdown=empty, target_valid=empty, foot_toy=empty, unsafe=empty,
                error=empty.float(), proximity_cost=phase, survival_reward=phase,
                progress_reward=phase, clock_reward=phase, touchdown_reward=phase,
                toy_hit=phase, fall=phase, goal=phase, outside=phase, sync=phase,
                ik_valid=stance, residual=phase, spread_cost=phase + .1, phase_cost=phase + .2,
                coordination_cost=phase + .3, approach_cost=phase + .4)
    row = statistics(task, batch, info)
    assert row["front_width_cm"] == pytest.approx(32.)
    assert row["rear_width_cm"] == pytest.approx(31.)
    assert row["rear_width_p95_cm"] == pytest.approx(35.5)
    assert row["fore_hind_span_cm"] == pytest.approx(36.)
    assert row["support_steps"] == [0, 0, 1, 1, 0]
    assert row["clock_match_rate"] == row["three_plus_rate"] == .5
    assert row["diagonal_match_rate"] is None
    assert row["handoff_under_three_rate"] == 1.
    assert row["stance_loaded_per_foot"] == [1., .5, 0., 1.]
    assert row["swing_unloaded_per_foot"] == [None, None, 1., None]
    assert row["gait_reward_version"] == 4
    assert (row["gait_cost_scale"], row["target_window_scale"], row["approach_cost_scale"]) == (.2, .1, .2)
    assert row["weighted_aux_cost"] == pytest.approx(.2 * (.1 + .2 + .3 + .4))
    for i, key in enumerate(("spread_cost", "phase_cost", "coordination_cost", "approach_cost"), 1):
        assert row[key] == pytest.approx(i / 10)


def test_summary_weights_steps_and_uses_scheduled_diagonal():
    a, b, all_four = [1, 0, 0, 1], [0, 1, 1, 0], [1, 1, 1, 1]

    def row(width, stance, actual):
        spans = torch.tensor([width, .27, .36]).expand(len(stance), 3)
        metrics = gait_statistics(spans, torch.tensor(stance).bool(), torch.tensor(actual).bool())
        return dict(steps=len(stance), **metrics)

    one = row(.30, [a], [b])  # Wrong diagonal despite two loaded feet.
    two = row(.34, [a, b, all_four], [a, b, all_four])
    assert one["diagonal_match_rate"] == 0.
    assert one["handoff_under_three_rate"] is None
    group = strict._gait_summary([one, two])
    assert group["support_steps"] == [0, 0, 3, 0, 1]
    assert group["front_width_cm"] == pytest.approx(33.)
    assert group["diagonal_match_rate"] == pytest.approx(2 / 3)
    assert group["clock_match_rate"] == .75
    assert group["stance_loaded_per_foot"] == [2 / 3, 1., 1., 2 / 3]
    assert group["swing_unloaded_per_foot"] == [1., .5, .5, 1.]
    assert group["swing_unloaded_rate"] == pytest.approx(4 / 6)


def test_eval_only_counts_through_each_terminal_transition(monkeypatch):
    class FinishFirstLane(strict.ManagerBasedRlEnv):
        def step(self, action):
            legs = self.action_manager.get_term("legs")
            legs.qpos[0, 0] = 3.3
            self.sim.forward()
            return super().step(action)

    monkeypatch.setattr(strict, "ManagerBasedRlEnv", FinishFirstLane)
    args = SimpleNamespace(device="cpu", toys=0, limit_n=.5, guidance=False, steps=4,
                           checkpoint=[], dr_profile="off", trace_dir=None)
    rows = list(strict.evaluate(args, seed=101))
    assert sorted(r["steps"] for r in rows) == [1, 4]
    assert all(sum(r["support_steps"]) == r["steps"] for r in rows)
    both = next(strict._summary_groups(rows))
    assert sum(both["support_steps"]) == 5
