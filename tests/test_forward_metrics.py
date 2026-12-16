"""Real rollout diagnostics use actual contact transitions, independent of target phase."""

from types import SimpleNamespace

import pytest
import torch

from t1.train import _completed_steps, statistics


def test_step_displacement_excludes_resets_partial_swings_and_low_bounces():
    loaded = torch.ones(6, 2, 4, dtype=torch.bool)
    loaded[:2, :, 0] = False
    loaded[3:5, :, 0] = False
    loaded[:1, :, 1] = False  # Started before this batch.
    loaded[4:, :, 2] = False  # Touchdown outside this batch.
    before = loaded.roll(1, 0)
    before[0] = True
    before[0, :, 1] = False
    done = torch.zeros(6, 2, dtype=torch.bool)
    done[1, 1] = True  # Disallow crossing the reset, even if still unloaded.
    done[5, 1] = True  # Touchdown on a terminal transition is valid.
    foot = torch.zeros(6, 2, 4, 3)
    foot[..., 2] = (~loaded).float() * 0.01
    foot[3:5, 0, 0, 2] = 0.009
    x_before = torch.zeros_like(foot[..., 0])
    x_before[0, 0, 0] = 0.12
    foot[2, 0, 0, 0] = 0.19
    foot[2, 1, 0, 0] = 9.0
    x_before[3, 1, 0] = 0.3
    foot[5, 1, 0, 0] = 0.27
    batch = dict(contact=before, next_contact=loaded, done=done)
    cm, keep = _completed_steps(batch, ~before & loaded, x_before, foot)
    assert cm[keep].tolist() == pytest.approx([7.0, -3.0])


def test_rollout_reports_phase_conditioned_rates_and_missing_step_length():
    def clock(phase):
        return (phase > 0.5)[..., None].expand(-1, -1, 4), None, None

    task = SimpleNamespace(
        gait=SimpleNamespace(name="example", hz=1., duty=0.5, clock=clock),
        patch=range(81), advance=lambda phase: 1. - phase, feet=lambda state: state[0],
    )
    phase = torch.tensor([[0., 1., 0., 1.]])
    feet = torch.zeros(1, 4, 4, 3)
    loaded = torch.ones(1, 4, 4, dtype=torch.bool)
    loaded[0, 1, :] = False
    loaded[0, 3, :2] = False
    no_event = torch.zeros_like(loaded)
    zero = torch.zeros_like(phase)
    batch = dict(s=(feet,), next_s=(feet, None, feet[..., 0, :]), phase=phase,
                 contact=loaded, next_contact=loaded, done=zero.bool(), reward=zero, action=zero)
    info = dict(touchdown=no_event, target_valid=no_event, foot_toy=no_event, unsafe=no_event,
                error=no_event.float(), proximity_cost=zero, survival_reward=zero, progress_reward=zero,
                clock_reward=zero, touchdown_reward=zero, toy_hit=zero, fall=zero, goal=zero,
                outside=zero, sync=zero)
    assert "stall_rate" not in statistics(task, batch, info)
    info.update(net_vx=torch.tensor([[-0.04, -0.02, 0.02, 0.20]]),
                stall_reward=zero - 1, swing_forward_reward=phase, push_reward=1. + phase)
    metrics = statistics(task, batch, info)
    assert metrics["net_forward_mps"] == pytest.approx(0.04)
    assert metrics["stall_rate"] == 0.5
    assert metrics["reverse_rate"] == 0.25
    assert metrics["swing_unloaded_rate"] == 0.75
    assert metrics["stance_loaded_rate"] == 1.
    assert metrics["completed_step_count"] == 0
    assert metrics["step_length_cm"] is None
    assert metrics["stall_reward"] == -1.
    assert metrics["swing_forward_reward"] == 0.5
    assert metrics["push_reward"] == 1.5
