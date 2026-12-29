"""Four-foot matched ranking on synthetic physical contact traces."""

import pytest
import torch

from .foot_transfer import transfer_guard


def _data():
    leg = torch.tensor([3, 1, 0, 2])
    active = torch.ones(10, 4, 12, dtype=torch.bool)
    forces = torch.zeros(*active.shape, 4)
    trial = dict(sole_toy_peak_n=forces.clone(), leg_toy_peak_n=forces.clone(),
                 sole_surface_peak_n=forces + 2000., sole_xy=torch.zeros(*forces.shape, 2),
                 fault=~active)
    return trial, leg, active, active[-1].clone()


def test_guard_excludes_controls_and_target_leg_and_compares_each_other_foot():
    trial, leg, alive, complete = _data()
    groups = torch.arange(4)
    sole = trial["sole_toy_peak_n"]
    sole[:, :, :2] = torch.nan  # The caller separately checks the controls.
    sole[4, groups, 2, leg] = 85.
    sole[9, groups, 3, (leg + 1) % 4] = .501  # Late wheel contact after load.
    sole[9, groups, 4, (leg + 2) % 4] = .501  # Equal count, different leg.
    sole[5, groups, 5, (leg + 1) % 4] = .5
    sole.requires_grad_()
    guard = transfer_guard(trial, leg, alive, complete)
    assert guard.shape == (4, 10, 10) and guard.dtype == torch.bool and not guard.requires_grad
    assert guard[:, 0, 3:].all() and guard[:, 3:, 0].all()  # Ground, target and .5 N are ignored.
    assert not guard[:, 0, 1:3].any() and guard[:, 1:3, 0].all()
    assert not guard[:, 1, 2].any() and not guard[:, 2, 1].any()


def test_guard_detects_sole_after_shank_and_hard_after_soft_but_not_peak_noise():
    trial, leg, alive, complete = _data()
    # Group 2 queries FL. All comparison events below occur on the RR assembly.
    trial["leg_toy_peak_n"][1, 2, 3:7, 3] = torch.tensor([3., 60., 60.01, 1.])
    trial["sole_toy_peak_n"][6, 2, 6, 3] = 1.
    guard = transfer_guard(trial, leg, alive, complete)
    assert not guard[2, 0, 1] and guard[2, 1, 0]
    assert guard[2, 1, 2] and guard[2, 2, 1]
    assert not guard[2, 2, 3] and guard[2, 3, 2]
    assert not guard[2, 1, 4] and guard[2, 4, 1]
    assert guard[[0, 1, 3]].all()


def test_guard_rejects_both_sides_of_incomplete_faulty_or_invalid_evidence():
    trial, leg, alive, complete = _data()
    complete[0, 2] = False  # Missing landing or terminal on last tick.
    alive[5:, 0, 3] = False
    trial["fault"][7, 0, 4] = True
    trial["leg_toy_peak_n"][5, 0, 5, 1] = torch.nan
    trial["sole_toy_peak_n"][6, 0, 6, 0] = -1.
    trial["sole_surface_peak_n"][0, 0, 7, 2] = torch.inf
    trial["sole_xy"][8, 0, 8, 2, 1] = torch.nan
    guard = transfer_guard(trial, leg, alive, complete)
    assert not guard[0, :7].any() and not guard[0, :, :7].any()
    assert guard[0, 7:, 7:].all() and guard[1:].all()
    with pytest.raises(ValueError):
        transfer_guard(trial, leg, alive, complete[:, 2:])


def test_new_wheel_side_contact_is_rejected_even_after_shank_contact():
    trial, leg, alive, complete = _data()
    foot = trial["foot_toy_peak_n"] = torch.zeros_like(trial["sole_toy_peak_n"])
    # All three queries hit the RR shank. B also hits the sidewall and C the tread.
    trial["leg_toy_peak_n"][1, 2, 2:5, 3] = 25.
    foot[8, 2, 3:5, 3] = 2.
    trial["sole_toy_peak_n"][8, 2, 4, 3] = 2.
    foot[5, 2, 5, 3] = torch.nan
    guard = transfer_guard(trial, leg, alive, complete)[2]
    assert not guard[0, 1] and guard[1, 0]
    assert not guard[1, 2] and guard[2, 1]
    assert not guard[3].any() and not guard[:, 3].any()
