"""Deterministic geometry and actor-input checks for the first FL challenge."""

import pytest
import torch

from planc_ppo.runtime import Runtime, local_height
from planc_ppo.unique import SIDES, audit, layout, target


def test_first_fl_only_one_candidate_reaches_the_pair_planner():
    result = audit()
    assert result["margin_m"] == .006
    cases = result["cases"]
    assert [row["index"] for row in cases] == [26,22,26,22]
    for row in cases:
        assert row["candidates"] == 49 and row["legal"] == 1
        x, y, z = target(row["side"])
        assert row["fl_goal_m"] == pytest.approx([x + row["base_x_m"], y, z], abs=1.e-6)
    # A stationary start has several geometrically clear but unacceptably close
    # alternatives. The moving snapshot excludes them even with zero margin.
    assert [row["clear_unpadded"] for row in cases] == [1,1,8,8]


def test_actor_a_sees_different_heights_without_a_target_channel():
    toys = torch.tensor([layout(side) for side in SIDES])
    assert toys.shape == (2,5,6) and (toys[...,2:5] > 0).all()
    env = Runtime(2,"cpu",toys)
    for x in (0.,.004):
        base = torch.tensor([x,0.,.406]).expand(2,3)
        height = local_height(base,torch.zeros(2),toys,env.grid)
        assert not torch.equal(height[0],height[1])
    with pytest.raises(ValueError):
        layout("ambiguous")
