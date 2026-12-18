"""Rollout statistics use fixed-shape reductions with JSON-compatible results."""

import json
from types import SimpleNamespace

import pytest
import torch

from t1.train import _host_metrics, _masked_mean, statistics


def test_packing_keeps_exact_integers_and_excludes_masked_nan():
    x = torch.tensor([float("nan"), -1.5, 2., 4.])
    keep = torch.tensor([False, True, False, True])
    counts = torch.tensor([[2**25 + 1, 4], [1, 0]])
    row = _host_metrics(
        dict(counts=counts, mean=x[1:].mean()),
        dict(valid=_masked_mean(x, keep), empty=_masked_mean(x[:0], keep[:0])),
    )
    assert row["counts"] == counts.tolist()
    assert type(row["counts"][0][0]) is int
    assert row["valid"] == x[keep].mean().item()
    assert row["empty"] is None
    json.dumps(row, allow_nan=False)


def _rollout(t=5, n=3):
    gen = torch.Generator().manual_seed(2026)

    def draw(*dims):
        return torch.rand(t, n, *dims, generator=gen)

    def clock(phase):
        return (phase[..., None] > .4).expand(-1, -1, 4), None, None

    task = SimpleNamespace(
        feet=lambda state: state[3], advance=lambda phase: phase, half_width=1.1, patch=range(81),
        gait=SimpleNamespace(name="test", hz=1., duty=.5, clock=clock),
        schedule=SimpleNamespace(gait=.2, target=.1, approach=.3, wheel=.4),
    )
    feet = draw(4, 3)
    feet[..., 0] += .5  # every foot in the field
    state = (draw(3), torch.eye(3).expand(t, n, 3, 3), draw(3), feet)
    batch = dict(
        s=state, next_s=state, phase=draw(), done=draw() < .05, reward=draw(), action=draw(12),
        contact=draw(4), next_contact=draw(4), route=draw(6), next_route=draw(6),
        wheel_forces=draw(2, 4, 3), wheel_toy_forces=draw(2, 4, 3), wheel_toy_hit=draw(2, 4) > .8,
        wheel_params=draw(4), dr_delay=draw(), dr_obs_delay=draw() < .5,
    )
    info = {k: draw() for k in (
        "proximity_cost", "survival_reward", "progress_reward", "clock_reward", "touchdown_reward",
        "sync", "net_vx", "stall_reward", "swing_forward_reward", "push_reward", "route_distance_m",
        "landing_toy_cost", "stance_slip_mps", "landing_cost", "spread_cost", "coordination_cost",
        "phase_cost", "approach_cost", "target_window_cost", "wheel_stumble_cost",
    )}
    info.update({k: draw() < .2 for k in ("toy_hit", "fall", "goal", "outside", "target_blocked")})
    info.update({k: draw(4) > .5 for k in (
        "touchdown", "target_valid", "foot_toy", "unsafe", "landing_overlap", "ik_valid",
    )})
    info.update(error=.07 * draw(4), residual=draw(12))
    return task, batch, info


@pytest.mark.parametrize("empty", [False, True])
def test_rollout_statistics_match_masked_reference(empty):
    task, batch, info = _rollout()
    if empty:
        info["touchdown"].zero_()
    landed = info["touchdown"]
    valid = landed & info["target_valid"]
    info["error"][~valid] = float("nan")
    row = statistics(task, batch, info)
    assert row["field_landings"] == row["touchdown_count"] == int(landed.sum())
    assert row["per_foot"] == landed.sum((0, 1)).tolist()
    assert row["target_guard_stops"] == int(info["target_blocked"].sum())
    assert row["waypoint_switches"] == batch["phase"].numel()
    assert row["wheel_stumble_rate"] == batch["wheel_toy_hit"][..., 2:].any(-1).float().mean((0, 1)).tolist()
    good = valid & ~info["foot_toy"] & ~info["unsafe"]
    for key, x, mask in (
        ("field_target_error_cm", 100 * info["error"], valid),
        ("field_precise_rate", good & (info["error"] <= .05), landed),
        ("field_precise_1cm_rate", good & (info["error"] <= .01), landed),
        ("field_toy_rate", info["foot_toy"], landed),
        ("field_landing_overlap_rate", info["landing_overlap"], landed),
    ):
        if mask.any():
            assert row[key] == pytest.approx(x[mask].float().mean().item())
        else:
            assert row[key] is None
    json.dumps(row, allow_nan=False)
