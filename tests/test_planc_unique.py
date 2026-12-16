"""Deterministic geometry and actor-input checks for the first FL challenge."""

import os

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
        assert row["fl_goal_m"] == pytest.approx([x - .20*row["commit_s"], y, z], abs=1.e-6)
    # Delaying the commit by a tick with no base motion leaves a few physically
    # clear but unacceptably close alternatives. At reset even zero margin
    # excludes them.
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


@pytest.mark.parametrize("side", SIDES)
def test_isaac_initial_observation_has_locked_fl_target(side):
    if not os.getenv("T1_ASSET"):
        pytest.skip("Set T1_ASSET to the local T1 USD for real Isaac Lab CPU tests")
    pytest.importorskip("isaaclab")
    from planc_ppo.tasks import make_env

    env = make_env(num_envs=2,device="cpu",speed=.2,phase=0.,unique=side)
    try:
        views, _ = env.reset()
        p = env.planc_runtime.planner
        expected = torch.tensor(target(side)).expand(2,3)
        torch.testing.assert_close(p.goal_w[:,0],expected,atol=1.e-5,rtol=0.)
        assert p.valid[:,0].all() and (views["student_b"][:, -16] == 1).all()
        rel = expected - env.read_state()["base"]
        torch.testing.assert_close(views["student_b"][:, -20:-17],rel,atol=1.e-5,rtol=0.)
        _, reward, done, _, info = env.step(torch.zeros(2,12))
        assert not done.any() and torch.isfinite(reward).all()
        assert not info["planc"]["blocked"].any()
        torch.testing.assert_close(p.goal_w[:,0],expected,atol=1.e-5,rtol=0.)
    finally:
        env.close()
