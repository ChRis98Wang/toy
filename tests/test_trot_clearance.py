"""Check the opt-in trot reward, differentiable sweep and strict simulator labels."""

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

from qyro_t1.registry import env_cfg
from t1.course import Toy
from t1.task import DEFAULT_REWARD, TROT_CLEARANCE, Task


def _state(task, p):
    q = task.home.expand(len(p), -1)
    r = torch.eye(3).expand(len(p), 3, 3)
    return p, r, torch.zeros_like(p), torch.zeros_like(p), q, torch.zeros_like(q)


def _step(task, p, failed=None):
    start = _state(task, p.new_tensor([0., 0., .38]).expand(len(p), 3))
    a = p.new_zeros(len(p), 12)
    c = p.new_full((len(p), 4), .5)
    return task.reward(start, _state(task, p), a, a, p.new_zeros(len(p)), c, c, external_failure=failed)


def test_signed_pace_scales_survival_and_clock_without_rewarding_rocking():
    task = Task(toys=0)
    assert task.reward_profile == DEFAULT_REWARD == "stable-progress"
    p = torch.tensor([[x, 0., .38] for x in (.004, 0., -.004, .002, .01)], requires_grad=True)
    _, _, _, old = _step(task, p)
    assert "toy_gaps" not in old
    torch.testing.assert_close(old["progress_reward"], torch.tensor([1.5, 0., -1.5, .75, 1.5]))
    torch.testing.assert_close(old["survival_reward"], torch.full((5,), .5))
    torch.testing.assert_close(old["clock_reward"], torch.full((5,), .6))

    task.reward_profile = TROT_CLEARANCE
    reward, done, _, info = _step(task, p)
    assert not done.any() and not info["proximity_cost"].any()
    assert info["toy_gaps"].shape == (5, 3) and (info["toy_gaps"] > 0).all()
    torch.testing.assert_close(info["progress_reward"], 1.25 * old["progress_reward"])
    for key in ("survival_reward", "clock_reward"):
        torch.testing.assert_close(info[key], old[key] * torch.tensor([1., .5, 0., .75, 1.]))
    assert reward[0] > reward[3] > reward[1] > reward[2]
    # Rocking loaded feet now incurs a slip and landing penalty. Verify that
    # the signed progress and pace bonuses alone still cancel at equal ±dx.
    assert reward[0] + reward[2] < 2 * reward[1]
    pace = info["progress_reward"] + info["survival_reward"] + info["clock_reward"]
    torch.testing.assert_close(pace[0] + pace[2], 2 * pace[1])
    torch.testing.assert_close(pace[4], pace[0])
    assert reward[4] < reward[0]
    reward.sum().backward()
    assert torch.isfinite(p.grad).all() and p.grad[3, 0] > 0


def test_failed_forward_steps_lose_bonuses_and_zero_command_is_finite():
    task = Task(toys=0, reward_profile=TROT_CLEARANCE)
    p = torch.tensor([[.004, 0., .38], [.004, 0., .19], [.004, .5, .38]])
    _, done, _, info = _step(task, p, torch.tensor([True, False, False]))
    # Simulator handles the external failure separately from fall and outside.
    assert done.tolist() == [False, True, True]
    for key in ("survival_reward", "progress_reward", "clock_reward"):
        assert not info[key].any()

    task = Task(toys=0, speed=0., reward_profile=TROT_CLEARANCE)
    reward, _, _, info = _step(task, p[:1])
    assert torch.isfinite(reward).all() and not info["progress_reward"].any()
    assert info["survival_reward"].item() == .5
    with pytest.raises(ValueError, match="trot"):
        Task(toys=0, gait="cat", reward_profile=TROT_CLEARANCE)


def test_quarter_sweep_finds_forefoot_and_shank_and_retains_gradients():
    task = Task(seed=7, toys=1, reward_profile=TROT_CLEARANCE)
    toy = task.toys[0]
    p = torch.tensor([[0., 0., .4]])
    p += torch.tensor([toy.x, toy.y, .001]) - task.feet(_state(task, p))[0, 0]
    # An exaggerated translation isolates the 1/4 sample from the old midpoint and end.
    start = _state(task, p - torch.tensor([.08, 0., 0.]))
    end = _state(task, (p + torch.tensor([.24, 0., 0.])).requires_grad_())
    assert task.path_clearance(start, end)[1].item() > 0
    a = torch.zeros(1, 12)
    c = torch.zeros(1, 4)
    args = start, end, a, a, torch.zeros(1), c, c
    _, _, _, info = task.reward(*args)
    gaps = info["toy_gaps"]
    assert gaps.shape == (1, 3) and gaps[0, 0] < gaps[0, 1] < 0 < gaps[0, 2]
    for i in (0, 1):
        grad = torch.autograd.grad(gaps[0, i], end[0], retain_graph=True)[0]
        assert torch.isfinite(grad).all() and grad[0, 2] > 0
    cost_grad = torch.autograd.grad(info["proximity_cost"].sum(), end[0])[0]
    assert torch.isfinite(cost_grad).all() and cost_grad[0, 2] < 0
    task.reward_profile = DEFAULT_REWARD
    _, _, _, old = task.reward(*args)
    assert old["proximity_cost"] < info["proximity_cost"]


def test_approach_ranking_follows_heading_and_cannot_override_boundary(monkeypatch):
    # Symmetric obstacle centered on a heightmap node. Only the forward candidate
    # would approach across the box. The second lane faces along world +Y.
    toy = Toy("box", .98, .01, .023, .023, .04, "")
    monkeypatch.setattr("t1.task.layout", lambda *args: [toy])
    task = Task(toys=1, reward_profile=TROT_CLEARANCE)
    task.candidates = torch.tensor([[.075, 0.], [-.075, 0.], [.10, 0.]])
    r = torch.eye(3).repeat(2, 1, 1)
    r[1, :2, :2] = torch.tensor([[0., -1.], [1., 0.]])
    # Align one real leg with the box per lane. The old zero-nominal
    # geometry would place every leg directly under the body centre.
    for leg, offset in ((0, -.075), (2, .10)):
        p = torch.tensor([[toy.x, toy.y, .38]]).repeat(2, 1)
        p[:, :2] -= (r[:, :2, :2] @ task.nominal[leg])
        target, valid = task.safe_target(p, r)
        assert valid[:, leg].all()
        expected = torch.tensor([toy.x, toy.y]) + r[:, :2, 0] * offset
        torch.testing.assert_close(target[:, leg], expected)
    task.candidates = torch.tensor([[toy.a, 0.], [toy.a + .0001, 0.]])
    target, valid = task.safe_target(p, r)
    assert not valid[:, leg].any() and torch.isnan(target[:, leg]).all()


def test_strict_collision_and_blocked_reset_keep_gaps_out_of_actor():
    cfg = env_cfg(play=True, limit_n=.5, toys=16)
    cfg.scene.num_envs = 3
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        legs = env.action_manager.get_term("legs")
        legs.task.reward_profile = TROT_CLEARANCE
        toy = legs.task.toys[0]
        sole = legs.task.feet(legs.state())[0, 0]
        legs.qpos[0, :3] += torch.tensor([toy.x, toy.y, toy.h - .008]) - sole
        legs.external_block[1] = True
        env.sim.forward()
        obs, _, terminated, _, _ = env.step(torch.zeros(3, 12))
        info = legs.info
        assert terminated.tolist() == [True, True, False]
        assert info["toy_termination"].tolist() == [True, False, False]
        assert torch.equal(info["toy_termination"], info["first_toy_force_n"] > .5)
        assert info["target_blocked"].tolist() == [False, True, False]
        assert info["toy_gaps"].shape == (3, 3) and torch.isfinite(info["toy_gaps"]).all()
        assert obs["actor"].shape == (3, 396)
        for key in ("survival_reward", "progress_reward", "clock_reward"):
            assert not info[key][:2].any()
    finally:
        env.close()
