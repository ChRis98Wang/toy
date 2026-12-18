"""Checks for strict labels, expected rewards, return gradients and checkpoint isolation."""

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

from qyro_t1.contacts import ToyContacts
from qyro_t1.registry import env_cfg
from t1 import leg_ik, world_reference
from t1.eth.returns import event_return, lambda_returns
from t1.learner import Learner
from t1.task import Task
from t1.toy_risk import ToyRisk, expected_reward
from t1.train import stack
from t1.warmup import ModelReplay


def test_gap_gradients_reach_the_action_but_not_frozen_risk_weights():
    model = ToyRisk().requires_grad_(False)
    action = torch.zeros(1, 3, requires_grad=True)
    hazard = model(.01 * action + .005).sigmoid()[None]
    terminal = torch.zeros_like(hazard, dtype=torch.bool)
    ret = event_return(torch.zeros_like(hazard), terminal, terminal, torch.ones_like(hazard),
                       gamma=.98, hazard=hazard)
    ret.sum().backward()
    assert torch.isfinite(action.grad).all() and (action.grad > 0).all()
    assert all(p.grad is None for p in model.parameters())


def test_expected_risk_reaches_direct_actor_through_wheel_wm_without_ik(monkeypatch):
    task = Task(toys=1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        agent = Learner(task, "cpu", hidden=32)
        # Fresh WMs have a zero output layer. Give the free joint increment
        # a small sensitivity to the action as it would have after warmup.
        torch.nn.init.normal_(agent.wm.net[-1].weight[12:15], std=.001)
    agent.configure_toy_risk("expected")
    head = agent.models["toy_risk"].requires_grad_(False)
    agent.wm.requires_grad_(False)

    def forbidden(*args, **kwargs):
        pytest.fail("Direct actions cannot depend on IK, planner targets or risk inference")

    for obj, name in ((task, "reference_action"), (task, "aim"), (leg_ik, "solve"),
                      (world_reference, "compose"), (world_reference, "prepare")):
        monkeypatch.setattr(obj, name, forbidden)
    p = torch.tensor([[0., 0., .38]])
    q = task.home[None]
    state = p, torch.eye(3)[None], p * 0, p * 0, q, q * 0
    toy = task.toys[0]
    p += torch.tensor([toy.x, toy.y, toy.h + .005]) - task.feet(state)[0, 0]
    phase, prev = torch.zeros(1), torch.zeros(1, 12)
    obs = agent.proprio(state, prev, phase)
    action = agent._action(obs, agent._scan(state, obs))
    with monkeypatch.context() as patch:
        patch.setattr(head, "forward", forbidden)
        torch.testing.assert_close(agent.act(state, prev, phase), action)
    terrain, geo = task.wm_inputs(state)
    next_state, *_ = agent.wm.step_full(state, terrain, action, prev, phase, geo, True)
    _, gaps = task.path_clearance(state, next_state, grouped=True)
    hazard = head(gaps).sigmoid()[None]
    mask = torch.zeros_like(hazard, dtype=torch.bool)
    ret = event_return(torch.zeros_like(hazard), mask, mask, torch.ones_like(hazard),
                       gamma=.99, hazard=hazard)
    ret.sum().backward()
    grads = [p.grad for p in agent.policy.parameters() if p.grad is not None]
    assert any(g.abs().sum() > 0 for g in grads) and all(torch.isfinite(g).all() for g in grads)
    assert all(p.grad is None for p in head.parameters())


def test_event_cut_and_hard_done_do_not_double_discount():
    reward = torch.tensor([[2., 2.], [4., 4.]], requires_grad=True)
    done = torch.tensor([[False, True], [False, False]])
    event = torch.tensor([[True, False], [False, False]])
    value = torch.tensor([[10., 10.], [20., 20.]], requires_grad=True)
    h = torch.tensor([[.25, .5], [1., 1.]], requires_grad=True)
    base = event_return(reward, done, event, value, .5)
    zero = event_return(reward, done, event, value, .5, hazard=h * 0)
    torch.testing.assert_close(zero, base, atol=0, rtol=0)
    result = event_return(reward, done, event, value, .5, hazard=h)
    torch.testing.assert_close(result, torch.tensor([5.75, 2.]))
    result.sum().backward()
    torch.testing.assert_close(h.grad, torch.tensor([[-5., 0.], [0., 0.]]))
    torch.testing.assert_close(value.grad, torch.tensor([[.375, 0.], [0., 0.]]))
    torch.testing.assert_close(reward.grad, torch.tensor([[1., 1.], [0., 0.]]))
    targets = lambda_returns(reward, done, value, .5, .5, hazard=h)
    assert not targets.requires_grad
    torch.testing.assert_close(targets, torch.tensor([[4.625, 2.], [4., 4.]]))
    with pytest.raises(ValueError, match="hazard"):
        lambda_returns(reward, done, value, .5, .5, hazard=h[:, :1])


def test_expected_reward_matches_solver_including_goal_fall_exit_and_reverse():
    task = Task(toys=0)
    # Regular, goal, fall, exited and reversing.
    p = torch.tensor([[0., 0., .38], [3.2, 0., .38], [.1, 0., .19], [.1, .5, .38], [.1, 0., .38]])
    p0 = p.clone()
    p0[:, 0] -= torch.tensor([.004, .004, .004, .004, -.002])
    q = task.home.expand(5, -1)
    rest = (torch.eye(3).expand(5, 3, 3), torch.zeros_like(p), torch.zeros_like(p), q, torch.zeros_like(q))
    a, c = torch.zeros(5, 12), torch.ones(5, 4)
    args = (p0, *rest), (p, *rest), a, a, torch.zeros(5), c, c
    normal, _, _, info = task.reward(*args)
    guard = ToyContacts(5, "cpu", .5)
    guard.first.fill_(1)
    raw, done, _, strict = task.reward(*args, external_failure=guard.first > 0)
    hit, _ = guard.terminate(raw, done, strict)
    assert info["goal"].tolist() == [False, True, False, False, False]
    for p_hit in (0., .3, 1.):
        estimate = expected_reward(normal, info, torch.full_like(normal, p_hit))
        torch.testing.assert_close(estimate, torch.lerp(normal, hit, p_hit))


def test_strict_labels_before_reset_and_shadow_checkpoint_round_trip():
    cfg = env_cfg(play=True, toys=16, limit_n=.5)
    cfg.scene.num_envs = 3
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        legs = env.action_manager.get_term("legs")
        agent = legs.agent
        original = agent.state_dict()
        agent.configure_toy_risk("shadow")
        toy = legs.task.toys[0]
        foot = legs.task.feet(legs.state())[0, 0]
        legs.qpos[0, :3] += torch.tensor([toy.x, toy.y, toy.h - .008]) - foot
        legs.external_block[1] = True
        env.sim.forward()
        obs, *_ = env.step(torch.zeros(3, 12))
        b = legs.transition
        assert obs["actor"].shape[-1] == 388
        assert b["done"].tolist() == [True, True, False]
        assert b["toy_termination"].tolist() == [True, False, False]
        assert torch.equal(b["toy_termination"], legs.info["first_toy_force_n"] > .5)
        _, gaps = legs.task.path_clearance(b["s"], b["next_s"], grouped=True)
        torch.testing.assert_close(gaps, b["toy_gaps"])
        # Reusing a window for two WM steps must not double count risk labels.
        live = stack([b])
        replay = ModelReplay().append(live)
        stats = agent.update(live, model_only=True, replay=replay, wm_batches=2)
        assert stats["wm_updates"] == 2 and stats["bptt_steps"] == 0
        assert stats["risk_positives"] == 1 and stats["risk_negatives"] == 2
        saved = agent.state_dict()
        assert saved["action_contract"] == "direct_joint_v1"
        restored = Learner(legs.task, "cpu")
        restored.load_state_dict(saved)
        assert restored.toy_risk_mode == "off"
        assert restored.optimizers["toy_risk"].state
        torch.testing.assert_close(restored.models["toy_risk"].state_dict(), saved["toy_risk"])
        with pytest.raises(ValueError, match="strict --toy-risk"):
            restored.update(stack([b]))
        restored.load_state_dict(original)
        assert "toy_risk" not in restored.models and "toy_risk" not in restored.optimizers
        with pytest.raises(ValueError, match="risk checkpoint"):
            agent.load_state_dict(original)
    finally:
        env.close()


def test_warmup_and_empty_scene_are_inert():
    agent = Learner(Task(toys=0), "cpu")
    agent.configure_toy_risk("expected")
    with pytest.raises(ValueError, match="strict contact"):
        agent._fit_risk({})
    data = torch.zeros(2, 4, dtype=torch.bool)
    stats = agent._fit_risk(dict(done=data, toy_termination=data, toy_gaps=torch.full((2, 4, 3), .6)))
    assert stats["predicted_toy_rate"] == stats["risk_negatives"] == 0
    head = agent.models["toy_risk"]
    head.negatives.fill_(1000)
    for hits, weight in [(0, 0.), (16, 0.), (40, .5), (64, 1.), (300, 1.)]:
        head.positives.fill_(hits)
        assert head.mix() == weight


def test_imagined_critic_weights_survival_before_current_step(monkeypatch):
    task = Task(toys=1)
    agent = Learner(task, "cpu", hidden=32)
    agent.policy_batch = 1
    agent.configure_toy_risk("expected")
    head = agent.models["toy_risk"]
    head.positives.fill_(64)
    head.negatives.fill_(1000)
    logit = torch.zeros(1, requires_grad=True)
    monkeypatch.setattr(head, "forward", lambda gaps: logit.expand_as(gaps[..., 0]))
    p = torch.tensor([[[0., 0., .38]]])
    q = task.home.view(1, 1, -1)
    batch = dict(
        s=(p, torch.eye(3).view(1, 1, 3, 3), torch.zeros_like(p), torch.zeros_like(p), q, torch.zeros_like(q)),
        prev_action=torch.zeros(1, 1, 12), phase=torch.zeros(1, 1), contact=torch.ones(1, 1, 4),
        done=torch.zeros(1, 1, dtype=torch.bool),
    )
    expected_loss, _, target, weights, metrics = agent._imagine(batch)
    grad, = torch.autograd.grad(expected_loss, logit)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert not weights.requires_grad and not target.requires_grad
    torch.testing.assert_close(weights[:, 0], 0.5**torch.arange(32))
    assert metrics["imagined_hazard"] == .5
    agent.configure_toy_risk("shadow")
    loss, _, targets, baseline, stats = agent._imagine(batch)
    assert baseline.all() and "imagined_hazard" not in stats
    agent.configure_toy_risk("off")
    off_loss, _, off_targets, off_weights, _ = agent._imagine(batch)
    for a, b in zip((loss, targets, baseline), (off_loss, off_targets, off_weights)):
        torch.testing.assert_close(a, b)
