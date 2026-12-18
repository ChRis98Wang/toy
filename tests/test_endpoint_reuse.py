"""The successor critic uses instantaneous clearance, never the swept minimum."""

import pytest
import torch

from t1 import robot
from t1.learner import Learner
from t1.task import Task


def _transition(task):
    p = torch.tensor([[0., 0., .38]])
    q = task.home[None].clone()
    rot, zero = torch.eye(3)[None], torch.zeros_like(p)
    if task.toys:
        # Lift across a toy so the midpoint and endpoint gaps cannot coincide.
        toy = task.toys[0]
        foot = robot.feet(p, rot, q)[0, 0]
        p += torch.tensor([toy.x, toy.y, toy.h + .04]) - foot
    before = p - torch.tensor([0., 0., .08]), rot, zero, zero, q, q * 0
    after = p.requires_grad_(), rot.clone().requires_grad_(), zero, zero, q.clone().requires_grad_(), q * 0
    a, phase, c = torch.zeros(1, 12), torch.zeros(1), torch.ones(1, 4)
    return before, after, a, a, phase, c, c


def test_successor_critic_reuses_endpoint_with_state_gradients(monkeypatch):
    task = Task(toys=1)
    agent = Learner(task, "cpu", hidden=16)
    args = _transition(task)
    before, after, a, _, phase, c, _ = args
    result = task.reward(*args, return_endpoint=True)
    gaps = result[-1].pop("endpoint_gaps")
    torch.testing.assert_close(result, task.reward(*args), atol=0, rtol=0, equal_nan=True)
    _, probes, radii = robot.toy_probes(after[0], after[1], after[4], whole_body=True)
    expected = task.toy_field.query(probes) - radii
    torch.testing.assert_close(gaps, expected, atol=0, rtol=0)
    _, old_probes, _ = robot.toy_probes(before[0], before[1], before[4], whole_body=True)
    midpoint = task.toy_field.query((old_probes + probes) / 2) - radii
    assert (midpoint < gaps - .01).any()
    reference = agent._critic_features(after, a, phase, c)

    def redundant(*args, **kwargs):
        pytest.fail("The successor critic queried the same toy field twice")

    monkeypatch.setattr(task.toy_field, "query", redundant)
    reused = agent._critic_features(after, a, phase, c, endpoint_gaps=gaps)
    torch.testing.assert_close(reused, reference, atol=0, rtol=0)
    inputs = (after[0], after[1], after[4])
    actual_grad = torch.autograd.grad(reused[..., -3:].sum(), inputs)
    expected_grad = torch.autograd.grad(reference[..., -3:].sum(), inputs)
    assert all(g.norm() > 0 for g in expected_grad)
    torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)


@pytest.mark.parametrize("toys,profile", [(0, None), (1, "legacy")])
def test_no_cached_endpoint_without_whole_body_geometry(toys, profile):
    task = Task(toys=toys)
    if profile is not None:
        task.reward_profile = profile
    args = _transition(task)
    _, _, _, info = task.reward(*args, return_endpoint=True)
    assert "endpoint_gaps" not in info
    _, after, a, _, phase, c, _ = args
    agent = Learner(task, "cpu", hidden=16)
    x = agent._critic_features(after, a, phase, c, endpoint_gaps=info.get("endpoint_gaps"))
    assert torch.isfinite(x).all()
    if not toys:
        assert (x[..., -3:] == .2).all()
