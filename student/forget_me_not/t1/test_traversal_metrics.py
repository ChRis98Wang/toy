"""First-traversal diagnostics on CPU, including reused solver buffers."""
import json
from types import SimpleNamespace

import pytest
import torch

from .traversal_metrics import CSV_FIELDS, TraversalMetrics, add_metrics


def test_first_contacts_net_distance_and_scheduled_swing():
    meter = TraversalMetrics()
    pending = torch.ones(3, dtype=torch.bool)
    terminal = torch.tensor([True, False, False])
    phase = torch.tensor([.25, .5, .75])
    gait = SimpleNamespace(clock=lambda p: (p[:, None] >= torch.tensor([.6, .6, .9, .9]), None, None))
    legs = SimpleNamespace(task=SimpleNamespace(gait=gait, advance=lambda p: p + .25), phase=phase)
    swing = meter.swing_mask(legs)
    phase.zero_()  # simulate Lab's auto-reset
    assert swing.tolist() == [[True] * 4, [False, False, True, True], [False] * 4]
    assert meter.swing_mask(SimpleNamespace()) is None
    peaks = torch.tensor([[60., .5, .5, 0.], [80., 0., 5., 0.], [0., 0., 0., 0.]])
    wheels = torch.zeros(3, 2)
    info = dict(leg_toy_peak_n=peaks, numeric_reset=torch.zeros_like(pending),
                step_dx_m=torch.tensor([1., 2., 70.]), episode_toy_events=torch.tensor([1, 1, 55]))
    meter.record(info, pending, terminal, wheel=wheels, swing=swing)
    pending &= ~terminal
    peaks.copy_(torch.tensor([[torch.nan] * 4, [68., 0., 90., 80.], [99.] * 4]))
    wheels.copy_(torch.tensor([[99., 99.], [.5, 80.], [99., 99.]]))
    swing.copy_(torch.tensor([[True] * 4, [False, False, False, True], [True] * 4]))
    info.update(numeric_reset=torch.tensor([False, False, True]),
                step_dx_m=torch.tensor([999., -.5, torch.nan]), episode_toy_events=torch.tensor([999, 4, 99]))
    meter.record(info, pending, torch.ones_like(pending), wheel=wheels, swing=swing)
    row = dict(episodes=3)
    add_metrics(row, [meter.report()])
    assert row["front_hit_episodes"] == 2 and row["front_hard_episodes"] == 1
    assert row["rear_hit_episodes"] == row["rear_hard_episodes"] == 1
    assert row["wheel_hit_episodes"] == row["wheel_hard_episodes"] == 1
    assert row["swing_hit_rate"] == 2 / 3 and row["swing_hard_rate"] == 1 / 3
    assert row["swing_leg_ticks"] == 7
    assert row["swing_hit_leg_tick_rate"] == 3 / 7 and row["swing_hard_leg_tick_rate"] == 1 / 7
    assert row["net_episodes"] == 2 and row["net_dx_m"] == 2.5 and row["net_toy_events"] == 5
    assert row["events_per_net_m"] == 2.
    json.dumps(row, allow_nan=False)


def test_overlapping_rear_and_wheel_groups_not_interchangeable():
    meter = TraversalMetrics()
    mask = torch.tensor([True, True])
    info = dict(leg_toy_peak_n=torch.tensor([[.5, .5, 90., 0.], [0., 0., 0., 60.]]),
                numeric_reset=~mask)
    meter.record(info, mask, mask, wheel=torch.tensor([[.5, 0.], [0., 60.]]), swing=torch.zeros(2, 4).bool())
    row = dict(episodes=2)
    add_metrics(row, [meter.report()])
    assert row["front_hit_rate"] == 0
    assert row["rear_hit_rate"] == 1 and row["rear_hard_rate"] == .5
    assert row["wheel_hit_rate"] == .5 and row["wheel_hard_rate"] == 0
    assert row["swing_hit_leg_tick_rate"] is None
    assert "events_per_net_m" not in row


def test_layout_weighting_failure_breakdown_and_legacy_missing_coverage():
    a = dict(episodes=1, front_hit_episodes=1, net_episodes=1, net_toy_events=5, net_dx_m=1.,
             swing_leg_ticks=1, swing_hit_leg_ticks=1, swing_hard_leg_ticks=1, wheel_hit_episodes=1)
    b = dict(episodes=9, front_hit_episodes=2, net_episodes=8, net_toy_events=7, net_dx_m=7.,
             swing_leg_ticks=19, swing_hit_leg_ticks=3, swing_hard_leg_ticks=2)
    summary = dict(episodes=10, goals=6, falls=1, outside=1, timeouts=1, faults=1,
                   arrival_events_only=1, arrival_peak_only=2, arrival_both=3)
    add_metrics(summary, [a, b])
    assert summary["front_hit_rate"] == .3 and "wheel_hit_rate" not in summary
    assert summary["events_per_net_m"] == 1.5
    assert summary["swing_hit_leg_tick_rate"] == .2 and summary["swing_hard_leg_tick_rate"] == .15
    assert summary["arrival_events_only_rate"] == 1 / 6
    assert summary["arrival_peak_only_rate"] == 2 / 6 and summary["arrival_both_rate"] == .5
    for key in ("fall_rate", "outside_rate", "timeout_rate", "fault_rate"):
        assert summary[key] == .1
    assert all(k in CSV_FIELDS for k in summary if k.endswith("_rate"))
    empty = dict(episodes=0, goals=0, arrival_both=0, faults=0)
    add_metrics(empty, [])
    assert empty["arrival_both_rate"] is None and empty["fault_rate"] is None
    assert "arrival_peak_only_rate" not in empty and "front_hit_rate" not in empty


@pytest.mark.parametrize("dx", [0., -2., float("nan")])
def test_missing_or_invalid_signals_are_not_zero(dx):
    meter = TraversalMetrics()
    assert meter.report() == {}
    mask = torch.tensor([True])
    info = dict(leg_toy_peak_n=torch.tensor([[torch.nan, 0., 2., 3.]]), numeric_reset=~mask,
                step_dx_m=torch.tensor([dx]), episode_toy_events=torch.tensor([2]))
    meter.record(info, mask, ~mask, wheel=torch.tensor([[2., 0.]]))
    meter.record(info, mask, mask)
    row = dict(episodes=1)
    add_metrics(row, [meter.report()])
    assert "front_hit_rate" not in row and "wheel_hit_rate" not in row and "swing_hit_rate" not in row
    assert row["rear_hit_rate"] == 1
    if dx != dx:
        assert "events_per_net_m" not in row
    else:
        assert row["events_per_net_m"] is None
    json.dumps(row, allow_nan=False)


def test_stream_captures_pre_reset_swing_and_arrival_failures():
    from .distill_rollout import Stream, report

    class Trial(Stream):
        def __init__(self):
            self.reset = torch.ones(4, dtype=torch.bool)
            self.model = SimpleNamespace(future_risk=None)
            gait = SimpleNamespace(clock=lambda p: ((p > .25)[:, None].expand(-1, 4), None, None))
            task = SimpleNamespace(gait=gait, advance=lambda p: p + .1)
            legs = SimpleNamespace(task=task, phase=torch.zeros(4))
            self.env = SimpleNamespace(legs=legs, max_episode_length=1, step_dt=.02)

        def _step(self, *_):
            legs = self.env.legs
            legs.phase.fill_(.7)
            off = torch.zeros_like(self.reset)
            leg = torch.zeros(4, 4)
            leg[:, 0] = torch.tensor([0., 59., 61., 100.])
            legs.wheel_peak_n = torch.zeros(4, 2)
            legs.info = dict(goal=self.reset, fall=off, outside=off, numeric_reset=off, timeout=off,
                             episode_toy_events=torch.tensor([0, 3, 1, 4]), step_dx_m=torch.ones(4),
                             leg_toy_peak_n=leg, episode_peak_toy_force_n=leg.amax(-1))
            return {}

    trial = Trial()
    row = report(trial._evaluate(None, None))
    add_metrics(row, [trial.hard_contacts])
    assert row["swing_hit_rate"] == .75 and row["swing_hard_rate"] == .5
    assert row["events_per_net_m"] == 2
    assert row["gentle_goal_rate"] == row["arrival_events_only_rate"] == .25
    assert row["arrival_peak_only_rate"] == row["arrival_both_rate"] == .25
    assert set(CSV_FIELDS).issubset(row)
