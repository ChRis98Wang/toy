"""Optimized student training must preserve command gradients and episode masks."""

import pytest
import torch

from . import distill_loss, risk_windows
from .distill_fk import command_feet
from .future_risk import future_labels
from . import test_mix_g_loss as fixture
from .train import make_optimizer


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_command_fk_matches_full_padded_kinematics_and_gradient(dtype):
    from t1 import robot

    rng = torch.Generator().manual_seed(31)
    # A slice of replay lanes is not contiguous.
    angles = torch.randn(8, 10, 12, generator=rng, dtype=dtype)[:, ::2].requires_grad_()
    full = angles.new_zeros(*angles.shape[:-1], len(robot.JOINT_NAMES))
    full.index_copy_(-1, torch.tensor(robot.ACTUATED_INDICES), angles)
    expected = robot.feet(angles.new_zeros(3), torch.eye(3, dtype=dtype), full)
    actual = command_feet(angles)
    torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
    seed = torch.randn(actual.shape, dtype=dtype, generator=rng)
    grad = torch.autograd.grad(actual, angles, seed)[0]
    ref = torch.autograd.grad(expected, angles, seed)[0]
    torch.testing.assert_close(grad, ref, rtol=0., atol=0.)


def test_packed_statistics_follow_original_chunk_addition_order():
    old = {}
    totals = None
    for v in [1.e8, -1.e8, 3.5, .0625]:
        row = dict(loss=torch.tensor(v, requires_grad=True), count=torch.tensor(33),
                   ppo_approx_kl=torch.tensor(v / 2))
        names, values = distill_loss._pack_metrics(row)
        assert not values.requires_grad
        totals = values if totals is None else totals + values
        for k, x in row.items():
            old[k] = old.get(k, 0.) + x.detach()
    torch.testing.assert_close(dict(zip(names, totals.unbind())), old, rtol=0., atol=0.)


def test_warning_counts_once_over_student_lanes(monkeypatch):
    model, batch, _ = fixture.AdaptiveLossTest().data()
    model.future_risk.widen()
    batch["valid"][:, 2] = False
    batch["leg_toy_peak_n"][:, 2] = torch.nan
    batch["leg_toy_peak_n"][8, 1, 0] = 90.
    alarms = torch.ones((*batch["valid"].shape, 2, 4), dtype=torch.bool)
    batch["issued_alarms"] = alarms
    valid = batch["valid"] & ~batch["takeover"]
    peaks, done = batch["leg_toy_peak_n"], batch["done"]
    y, mask = future_labels(peaks, valid, done, steps=risk_windows.STEPS)
    expected = risk_windows.warning_counts(alarms, peaks, valid, done, y, mask).sum(-1)
    original = risk_windows.warning_counts
    calls = []

    def count(*args):
        calls.append(args[0].shape)
        return original(*args)

    monkeypatch.setattr(risk_windows, "warning_counts", count)
    stats = distill_loss.update_student(model, make_optimizer(model, 0.), model.initial(3),
                                        batch, batch_envs=1, precision_distill=True)
    assert calls == [alarms.shape]
    for ms, row in zip((120, 200), expected):
        for key, value in zip(("onsets", "detected", "quiet", "false"), row):
            assert stats[f"warn80_{ms}_{key}"] == value.item()
