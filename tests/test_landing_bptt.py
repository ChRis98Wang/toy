"""Controlled gradient test for the real 32-step TGI graph, not a trained policy score."""

import pytest
import torch

from t1.learner import Learner
from t1.task import Task


@pytest.mark.parametrize("mode", ["off", "expected"])
def test_final_landing_toy_reaches_first_action_unless_cut(monkeypatch, mode):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        task = Task("cpu", seed=101, toys=16)
        agent = Learner(task, "cpu", hidden=32)
    assert agent.horizon == 32 and agent.wm_window == 8 and agent.policy_batch == 2048
    agent.policy_batch = 3
    survival = 1.0
    if mode == "expected":
        # Use a constant calibrated hazard to isolate the discount on the
        # last landing. Test gradients through varying hazards separately.
        agent.configure_toy_risk(mode)
        head = agent.models["toy_risk"].requires_grad_(False)
        head.positives.fill_(64)
        head.negatives.fill_(64)
        monkeypatch.setattr(head, "forward", lambda gaps: torch.full_like(gaps[..., 0], -4.))
        survival = 1.0 - torch.tensor(-4.).sigmoid().item()
        monkeypatch.setattr("t1.learner.expected_reward", lambda reward, info, h: reward)
    wm = agent.wm
    # The initial WM output layer is zero. Give the actual WM a small lateral
    # response to a[0]. Keep the synthetic displacement below the available
    # 10 mm overlap over all 32 steps, even with a nonzero IK component.
    with torch.no_grad():
        wm.net[0].weight.zero_()
        wm.net[0].weight[0, -26] = 1.0  # a[0] precedes 11 actions, 12 previous actions and sin/cos.
        wm.net[-1].weight[1, 0] = 0.00015
        wm.net[-1].bias[1] = -0.00015 * wm.net[:-1](torch.zeros(wm.in_dim))[0]
        # Remove value bootstrapping, leaving only the last landing cost as a signal.
        agent.critic.net[-1].weight.zero_()
        agent.critic.net[-1].bias.zero_()
    for module in (wm, agent.critic, agent.fpm):
        module.requires_grad_(False)

    p = torch.tensor([[[0.0, 0.0, 0.43]]])
    state = (p, torch.eye(3)[None, None], p * 0, p * 0, task.home[None, None], torch.zeros(1, 1, 14))
    toy = task.toys[3]
    # Place the front left sole close to the edge of a cylinder in projection.
    p[..., :2] += p.new_tensor([toy.x, toy.y + toy.a + 0.012]) - task.feet(state)[..., 0, :2]
    batch = dict(s=state, prev_action=torch.zeros(1, 1, 12), phase=torch.zeros(1, 1),
                 contact=torch.ones(1, 1, 4), done=torch.zeros(1, 1, dtype=torch.bool))
    original = task.reward
    actions, costs = [], []

    def isolate(*args, **kwargs):
        # Prescribe a single, unambiguous FL touchdown at step 32. Leave the
        # entire WM state evolution and production reward computation intact.
        if len(costs) == 31:
            air = torch.zeros_like(args[5])
            load = air.clone()
            load[:, 0] = 1.
            args = (*args[:5], air, load)
        reward, done, event, info = original(*args, **kwargs)
        if len(costs) == 31:
            assert event.all() and info["landing_overlap"][:, 0].all()
        costs.append(info["landing_toy_cost"])
        # All lanes get the final bad landing. Lane 1 has an earlier cut, lane 2 terminates.
        if len(costs) < 32:
            event = torch.zeros_like(event)
        done = torch.zeros_like(done)
        if len(costs) == 16:
            event[1] = done[2] = True
        if len(costs) == 32 and torch.is_grad_enabled():
            # Check that the production reward actually subtracts this diagnostic.
            weight, = torch.autograd.grad(reward.sum(), costs[-1], retain_graph=True)
            torch.testing.assert_close(weight, -torch.ones_like(weight))
        reward = -costs[-1] if len(costs) == 32 else torch.zeros_like(reward)
        return reward, done, event, info

    monkeypatch.setattr(task, "reward", isolate)

    def run(epsilon):
        actions.clear()
        costs.clear()

        def perturb(_module, _inputs, action):
            if not actions:
                action = action.clone()
                action[:, 0] += epsilon
            actions.append(action)
            return action

        handle = agent.policy.register_forward_hook(perturb)
        try:
            loss = agent._imagine(batch)[0]
        finally:
            handle.remove()
        assert len(actions) == len(costs) == 32
        return loss

    loss = run(0.0)
    torch.testing.assert_close(loss, (agent.gamma * survival)**31 * costs[-1][0] / 3)
    first, = torch.autograd.grad(loss, actions[0], retain_graph=True)
    # Exclude the direct gradients from all later uses of the same actor.
    actor, = torch.autograd.grad(actions[0], agent.policy.net[-1].weight, grad_outputs=first)
    assert torch.isfinite(first).all() and torch.isfinite(actor).all()
    assert first[0, 0].abs() > 1e-6 and actor.norm() > 1e-6
    assert not first[1:].any()

    # Recompute the whole rollout, including selected landing positions.
    # Stay above float32 quantization of the tiny position response.
    eps = 2e-2
    with torch.no_grad():
        finite_difference = (run(eps) - run(-eps)) / (2 * eps)
    torch.testing.assert_close(first[0, 0], finite_difference, rtol=0.03, atol=1e-6)
