"""Condition hard-impact risk on actual contacts, never on nominally clear steps."""
from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

from t1.actor_graph import _inputs
from t1.contact_geometry import grouped_gaps
from t1.learner import Learner
from t1.task import Task


def _learner():
    task = Task(seed=101, toys=16, gait="cat-smooth")
    task.contact_cost_scale = .5
    return Learner(task, "cpu", hidden=16)


def test_fit_conditional_labels_and_pre_update_scores_and_restore():
    agent = _learner()
    contact = agent._add_contact_risk()
    hit = torch.tensor([[True, False, False, True]])
    hard = torch.tensor([[1., 0., 0., 0.]])
    gaps = torch.tensor([[[-.01, .03, .04], [.03, .02, .04], [.03, .025, .02], [.04, .03, .02]]])
    batch = dict(toy_hit=hit, hard_hit=hard, toy_gaps=gaps, done=torch.zeros_like(hit))
    assert set(_inputs(batch)) == {"done"}
    assert agent.task.hard_hit_weight == 0.
    assert "hard_risk_mix" not in agent._fit_contact_risk(batch)
    baseline = deepcopy(agent.state_dict())
    assert "hard_risk" not in baseline
    agent.task.hard_hit_weight = 2.
    with pytest.raises(ValueError, match="hard_hit"):
        agent._fit_contact_risk(dict(batch, hard_hit=hard[:, :1]))
    severity = agent._add_hard_risk()
    logits = severity(gaps).detach()
    joint = contact(gaps).detach().sigmoid() * logits.sigmoid()
    stats = agent._fit_contact_risk(batch)
    assert stats["hard_risk_samples"] == 2
    assert stats["hard_risk_positives"] == stats["hard_risk_negatives"] == 1
    assert stats["hard_risk_mix"] == 0
    torch.testing.assert_close(stats["hard_risk_bce"], F.binary_cross_entropy_with_logits(logits[hit], hard[hit]))
    torch.testing.assert_close(stats["hard_risk_cond_brier"], (logits[hit].sigmoid() - hard[hit]).square().mean())
    torch.testing.assert_close(stats["hard_risk_brier"], (joint - hard).square().mean())
    torch.testing.assert_close(stats["predicted_hard_hit_rate"], joint.mean())
    assert stats["predicted_hard_hit_rate"] <= stats["predicted_toy_rate"]
    state = deepcopy(agent.state_dict())
    clone = _learner()
    clone.task.hard_hit_weight = 2.
    clone.load_state_dict(state)
    # A clean rollout must not move the conditional head via stale Adam momentum.
    empty = clone._fit_contact_risk(dict(batch, toy_hit=hit & False, hard_hit=hard * 0))
    assert empty["hard_risk_samples"] == empty["hard_risk_bce"] == empty["hard_risk_cond_brier"] == 0
    torch.testing.assert_close(clone.models["hard_risk"].state_dict(), state["hard_risk"])
    torch.testing.assert_close(clone.optimizers["hard_risk"].state_dict(), state["optimizers"]["hard_risk"])
    clone.load_state_dict(baseline)
    assert "hard_risk" not in clone.models and "hard_risk" not in clone.optimizers


def test_joint_probability_gating_and_actor_gradient(monkeypatch):
    agent = _learner()
    agent.horizon = 1
    task = agent.task
    contact, severity = agent._add_contact_risk(), agent._add_hard_risk()
    for model in agent.models.values():
        if model is not agent.policy:
            model.requires_grad_(False)
    # Contact is halfway through its ramp, severity initially has only hard hits.
    contact.positives.fill_(40)
    contact.negatives.fill_(100)
    severity.positives.fill_(80)
    p = torch.tensor([[[0., 0., .40]]])
    q = task.home.view(1, 1, -1)
    s = p, torch.eye(3)[None, None], p * 0, p * 0, q, q * 0
    toy = task.toys[3]
    p[..., :2] += p.new_tensor([toy.x, toy.y + toy.a + .025]) - task.feet(s)[..., 0, :2]
    batch = dict(s=s, prev_action=torch.zeros(1, 1, 12), phase=torch.zeros(1, 1),
                 contact=torch.ones(1, 1, 4), done=torch.zeros(1, 1, dtype=torch.bool))
    # Give the untrained WM a small dependence on the lateral action. Keep the
    # actual world-IK policy, probe geometry and differentiable reward path.
    transition = agent._transition
    actions, recorded = [], []

    def move(state, action, *args):
        prediction, previous = transition(state, action, *args)
        actions.append(action)
        nxt = prediction[0]
        moved = nxt[0] + action[:, :1] * action.new_tensor([0., .001, 0.])
        return (((moved, *nxt[1:]), *prediction[1:]), previous)

    monkeypatch.setattr(agent, "_transition", move)
    original = task.reward

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        recorded.append(grouped_gaps(result[-1]["probe_gaps"]).detach())
        return result

    monkeypatch.setattr(task, "reward", record)
    ids = torch.arange(1)
    with torch.no_grad():
        baseline = agent._imagine(batch, ids)
        assert "imagined_hard_hit_cost" not in baseline[-1]
        task.hard_hit_weight = 2.
        cold = agent._imagine(batch, ids)
        assert cold[-1]["imagined_hard_hit_cost"] == 0
        torch.testing.assert_close(cold[0], baseline[0])
        severity.negatives.fill_(40)
        task.risk_feedback = False
        assert agent._imagine(batch, ids)[-1]["imagined_hard_hit_cost"] == 0
    task.risk_feedback = True
    task.hard_hit_weight = 0.
    before = agent._imagine(batch, ids)
    task.hard_hit_weight = 2.
    after = agent._imagine(batch, ids)
    gaps = recorded[-1]
    expected = .5 * 2. * .5 * .5 * contact(gaps).sigmoid() * severity(gaps).sigmoid()
    price = after[-1]["imagined_hard_hit_cost"]
    torch.testing.assert_close(price, expected.mean())
    assert price > 0
    torch.testing.assert_close(after[0] - before[0], price)
    torch.testing.assert_close(after[3], before[3])
    torch.testing.assert_close(after[-1]["imagined_event_share"], before[-1]["imagined_event_share"])
    g0, = torch.autograd.grad(before[0], actions[-2])
    g1, = torch.autograd.grad(after[0], actions[-1])
    assert torch.isfinite(g1).all() and (g1 - g0)[0, 0] < 0.
