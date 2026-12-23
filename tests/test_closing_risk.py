"""Impact supervision, paired features and the teacher's action gradient."""

from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

from t1.actor_graph import _inputs
from t1.contact_geometry import grouped_gaps
from t1.contact_risk import ClosingRisk, ContactRisk
from t1.learner import Learner
from t1.physics_context import PHYSICS_DIM
from t1.task import Task


def context(*shape):
    physics = torch.zeros(*shape, PHYSICS_DIM)
    physics[..., :12] = 80.
    return physics


def test_local_monotone_severity_and_fixed_episode_conditioning():
    model = ClosingRisk()
    physics = context(5)
    physics[4, -5] = 1.
    physics[4, -2] = .5
    with torch.no_grad():
        model.raw_domain.fill_(.3)
    gaps = torch.full((5, 25), .2)
    gaps[:, 8] = 0.
    gaps[3, 9] = 0.
    speeds = torch.zeros_like(gaps)
    speeds[1, 8] = 1.5
    speeds[2, 9] = 2.5
    condition = model.condition(physics)
    scores = model(gaps.requires_grad_(), speeds.requires_grad_(), condition)
    assert scores[1] > scores[0] and scores[4] > scores[0]
    # A distant fast probe or another identical rim sample cannot raise the risk.
    assert scores[0] == scores[2] == scores[3]
    dg, dv = torch.autograd.grad(scores.sum(), (gaps, speeds))
    assert (dg <= 0.).all() and (dv >= 0.).all() and dv[1, 8] > 0.
    assert dv[2, 9] == 0.


def learner():
    task = Task(seed=101, toys=16, gait="trot-precision")
    task.contact_cost_scale = 1.
    task.hard_hit_weight = 1.
    task.hard_hit_model = "closing"
    return Learner(task, "cpu", hidden=16)


def test_only_contacts_train_closing_and_checkpoint_tracks_its_type():
    agent = learner()
    hit = torch.tensor([[True, True, False, False]])
    hard = torch.tensor([[1., 0., 0., 0.]])
    gaps = torch.zeros(1, 4, 25)
    speeds = torch.zeros_like(gaps)
    speeds[:, 0, 0] = 2.
    speeds[:, 2:] = 3.
    dr = context(1, 4)
    batch = dict(toy_hit=hit, hard_hit=hard, toy_gaps=grouped_gaps(gaps), done=torch.zeros_like(hit),
                 hard_gaps=gaps, hard_closing=speeds, dr_physics=dr)
    assert set(_inputs(batch)) == {"done", "dr_physics"}
    with pytest.raises(ValueError, match="paired"):
        agent._fit_contact_risk(dict(batch, hard_closing=speeds[..., :3]))
    assert "contact_risk" not in agent.models
    head = agent._add_hard_risk()
    logits = head(gaps, speeds, head.condition(dr)).detach()
    stats = agent._fit_contact_risk(batch)
    torch.testing.assert_close(stats["hard_risk_bce"], F.binary_cross_entropy_with_logits(logits[hit], hard[hit]))
    assert stats["hard_risk_cond_base_brier"] == .25
    assert stats["hard_risk_samples"] == 2 and head.positives == head.negatives == 1
    assert head.raw_speed[0] > 0. and not head.raw_speed[1:].any()
    state = deepcopy(agent.state_dict())
    other = learner()
    other.task.hard_hit_model = "gap"
    assert isinstance(other._add_hard_risk(), ContactRisk)
    legacy = deepcopy(other.state_dict())
    other.load_state_dict(state)
    assert other.task.hard_hit_model == "closing" and isinstance(other.models["hard_risk"], ClosingRisk)
    empty = other._fit_contact_risk(dict(batch, toy_hit=hit & False, hard_hit=hard * 0))
    assert empty["hard_risk_samples"] == 0
    torch.testing.assert_close(other.models["hard_risk"].state_dict(), state["hard_risk"])
    torch.testing.assert_close(other.optimizers["hard_risk"].state_dict(), state["optimizers"]["hard_risk"])
    other.load_state_dict(legacy)
    assert other.task.hard_hit_model == "gap" and isinstance(other.models["hard_risk"], ContactRisk)


def test_imagination_speed_gradient_without_future_labels(monkeypatch):
    # Hold clearance fixed and vary just one probe's speed through the sent command.
    agent = learner()
    agent.horizon = 1
    task = agent.task
    contact, severity = agent._add_contact_risk(), agent._add_hard_risk()
    for model in (contact, severity):
        model.requires_grad_(False)
        model.positives.fill_(64)
        model.negatives.fill_(64)
    p = torch.tensor([[[0., 0., .40]]])
    q = task.home.view(1, 1, -1)
    s = p, torch.eye(3)[None, None], p * 0., p * 0., q, q * 0.
    batch = dict(s=s, prev_action=torch.zeros(1, 1, 12), phase=torch.zeros(1, 1),
                 contact=torch.ones(1, 1, 4), done=torch.zeros(1, 1, dtype=torch.bool),
                 dr_physics=context(1, 1))
    reward = task.reward
    actions = []

    def probe(*args, **kwargs):
        result = reward(*args, **kwargs)
        action = args[2]
        actions.append(action)
        info = result[-1]
        info["probe_gaps"] = torch.zeros_like(info["probe_gaps"])
        info["probe_closing"] = F.pad(1. + action[:, :1].tanh(), (0, 24))
        return result

    monkeypatch.setattr(task, "reward", probe)
    ids = torch.arange(1)
    severity.negatives.zero_()
    cold = agent._imagine(batch, ids)
    severity.negatives.fill_(64)
    active = agent._imagine(batch, ids)
    cost = active[-1]["imagined_hard_hit_cost"]
    assert cost > 0 and cold[-1]["imagined_hard_hit_cost"] == 0
    torch.testing.assert_close(active[0] - cold[0], cost)
    g0, = torch.autograd.grad(cold[0], actions[0])
    g1, = torch.autograd.grad(active[0], actions[1])
    assert torch.isfinite(g1).all() and g1[0, 0] > g0[0, 0]
    torch.testing.assert_close(g1[:, 1:], g0[:, 1:])
