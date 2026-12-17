"""Observed wheel impacts include rolling contacts without a touchdown."""

import json

import torch

from t1.train import wheel_statistics


def test_wheel_rates_use_solver_hits_and_preserve_support_history():
    hits = torch.zeros(2, 2, 2, 4, dtype=torch.bool)
    toy = torch.zeros(2, 2, 2, 4, 3)
    before = torch.zeros(2, 2, 4)
    after = torch.zeros_like(before)
    # A short front-edge strike while RL stays loaded. Its mean force is
    # below the hit threshold, but the physics substep crossed it.
    hits[0, 0, 0, 2] = True
    toy[0, 0, 0, 2, 0] = -.25
    before[0, 0, 2] = after[0, 0, 2] = 1
    # Simultaneous front and back strikes count once on the touchdown step.
    hits[1, 1, 0, 2:] = True
    toy[1, 1, 0, 2:, :2] = torch.tensor([[-3., -4.], [3., 4.]])
    after[1, 1, 2] = 1
    # RR hits during swing. A vertical force at the side is not support.
    hits[0, 1, 1, 3] = True
    toy[0, 1, 1, 3] = torch.tensor([0., 8., 10.])
    hits[1, 0, 1, :2] = True
    toy[1, 0, 1, :2, 2] = torch.tensor([12., -4.])
    after[1, 0, 3] = 1
    total = toy.clone()
    total[..., 0, 0, 2] += 40. * after[..., 2]
    row = wheel_statistics(dict(wheel_forces=total, wheel_toy_forces=toy,
                                wheel_toy_hit=hits, contact=before, next_contact=after))
    assert row["wheel_toy_hit_rate_by_sector"] == [[0., 0., .5, .25], [.25, .25, 0., .25]]
    assert row["wheel_stumble_rate"] == [.5, .25]
    assert row["wheel_supported_stumble_rate"] == [.5, 0.]
    assert row["wheel_sustained_stumble_rate"] == [.25, 0.]
    assert row["wheel_ground_bottom_fz_n"] == [20., 0.]
    assert row["wheel_toy_bottom_fz_n"] == [0., 3.]
    assert row["wheel_toy_top_fz_n"] == [0., -1.]
    assert row["wheel_toy_side_fxy_n"] == [10.25 / 4, 2.]
    json.dumps(row, allow_nan=False)


def test_missing_wheel_labels_do_not_imply_zero_hits():
    assert wheel_statistics({}) == {}
    assert wheel_statistics(dict(wheel_toy_hit=torch.zeros(1, 1, 2, 4))) == {}
