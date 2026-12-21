"""Continuing hits are per-interval costs and labels, never virtual terminations."""

import pytest
import torch
from torch.nn import functional as F

from t1.contact_geometry import grouped_gaps
from t1.contact_risk import ContactRisk, hit_cost
from t1.learner import Learner
from t1.task import Task


def test_grouped_risk_is_monotone_and_requires_both_classes():
    head = ContactRisk().requires_grad_(False)
    action = torch.zeros(3, requires_grad=True)
    probes = torch.full((25,), .50)
    probes[[1, 5, 24]] = .01 * action
    loss = hit_cost(head(grouped_gaps(probes)).sigmoid(), .5)
    loss.backward()
    assert torch.isfinite(action.grad).all() and (action.grad < 0.).all()
    assert all(p.grad is None for p in head.parameters())
    for hits, misses, mix in [(0, 90, 0.), (16, 80, 0.), (80, 40, .5), (64, 64, 1.)]:
        head.positives.fill_(hits)
        head.negatives.fill_(misses)
        assert head.mix() == mix


def test_fit_uses_natural_hit_rate_and_resumes_with_optimizer():
    task = Task(seed=101, toys=16, gait="cat-smooth")
    task.contact_cost_scale = .5
    learner = Learner(task, "cpu", hidden=16)
    old = learner.state_dict()
    assert "contact_risk" not in old
    # One hit but no terminations, e.g. a wheel already in sustained contact.
    hits = torch.tensor([[True, False, False, False]])
    gaps = torch.tensor([[[-.01, .03, .04], [.03, .02, .04], [.03, .025, .02], [.04, .03, .02]]])
    batch = dict(toy_hit=hits, toy_gaps=gaps, done=torch.zeros_like(hits))
    initial = ContactRisk()(gaps).detach()
    stats = learner._fit_contact_risk(batch)
    assert stats["risk_positives"] == 1 and stats["risk_negatives"] == 3
    torch.testing.assert_close(stats["risk_bce"], F.binary_cross_entropy_with_logits(initial, hits.float()))
    torch.testing.assert_close(stats["risk_brier"], (initial.sigmoid() - hits.float()).square().mean())
    assert stats["contact_risk_cost"].item() == pytest.approx(.15)
    assert stats["real_toy_rate"] == .25 and stats["risk_mix"] == 0.
    saved = learner.state_dict()
    restored = Learner(task, "cpu", hidden=16)
    restored.load_state_dict(saved)
    assert restored.optimizers["contact_risk"].state
    torch.testing.assert_close(restored.models["contact_risk"].state_dict(), saved["contact_risk"])
    restored.load_state_dict(old)
    assert "contact_risk" not in restored.models and "contact_risk" not in restored.optimizers


def test_imagined_hit_cost_preserves_all_discounts_and_returns_gradients():
    # Initial WM outputs no motion. A sole near a toy produces the same risk
    # at each of 32 steps. No terminal, event cut or survival discount applies.
    task = Task(seed=101, toys=16, gait="cat-smooth")
    task.contact_cost_scale = .5
    learner = Learner(task, "cpu", hidden=16)
    learner.policy_batch = 1
    risk = learner._add_contact_risk()
    for net in (learner.wm, learner.critic, learner.fpm, risk):
        net.requires_grad_(False)
    p = torch.tensor([[[0., 0., .40]]])
    q = task.home.view(1, 1, -1)
    state = p, torch.eye(3)[None, None], p * 0, p * 0, q, q * 0
    toy = task.toys[3]
    p[..., :2] += p.new_tensor([toy.x, toy.y + toy.a + .025]) - task.feet(state)[..., 0, :2]
    p.requires_grad_()
    batch = dict(s=state, prev_action=torch.zeros(1, 1, 12), phase=torch.zeros(1, 1),
                 contact=torch.ones(1, 1, 4), done=torch.zeros(1, 1, dtype=torch.bool))
    before, _, _, _, off = learner._imagine(batch)
    assert off["imagined_contact_risk_cost"] == 0.
    risk.positives.fill_(64)
    risk.negatives.fill_(64)
    after, _, _, alive, on = learner._imagine(batch)
    assert alive.all() and on["imagined_event_share"] == 0.
    price = on["imagined_contact_risk_cost"]
    assert 0. < price < .6
    torch.testing.assert_close(after - before, price * (learner.gamma ** torch.arange(32)).sum(),
                               atol=2e-5, rtol=1e-5)
    # Increasing sole clearance lowers the added cost through the swept probes.
    grad, = torch.autograd.grad(after - before, p)
    assert torch.isfinite(grad).all() and grad[0, 0, 1] < 0.


def test_shadow_keeps_fit_but_removes_cost_from_imagination():
    task = Task(seed=101, toys=16, gait="cat-smooth")
    task.risk_feedback = False
    task.contact_cost_scale = 1.
    agent = Learner(task, "cpu", hidden=16)
    agent.policy_batch = 1
    risk = agent._add_contact_risk()
    risk.positives.fill_(64)
    risk.negatives.fill_(64)
    p = torch.tensor([[[0., 0., .40]]])
    q = task.home.view(1, 1, -1)
    state = p, torch.eye(3)[None, None], p * 0, p * 0, q, q * 0
    toy = task.toys[3]
    p[..., :2] += p.new_tensor([toy.x, toy.y + toy.a + .025]) - task.feet(state)[..., 0, :2]
    batch = dict(s=state, prev_action=torch.zeros(1, 1, 12), phase=torch.zeros(1, 1),
                 contact=torch.ones(1, 1, 4), done=torch.zeros(1, 1, dtype=torch.bool))
    with torch.no_grad():
        shadow, _, _, _, info = agent._imagine(batch)
        assert risk.mix().item() == 1. and info["imagined_contact_risk_cost"] == 0.
        task.risk_feedback = True
        active, _, _, _, info = agent._imagine(batch)
        assert info["imagined_contact_risk_cost"] > 0. and active > shadow
