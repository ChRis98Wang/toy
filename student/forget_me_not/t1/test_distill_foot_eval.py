"""First-support and selection diagnostics using the real lock and footprint tests."""
import json
from types import SimpleNamespace

import pytest
import torch

from .distill_foot_eval import diagnostic_summary
from .distill_policy import JointStudent
from .distill_touchdown import LandingObserver
from .test_candidate_lock import _observations
from .test_candidate_risk import geometry


def _legs(n, task):
    yaw = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]).repeat(n, 1, 1)
    pose = torch.tensor([1., .5, .4]).repeat(n, 1)
    return SimpleNamespace(task=task, held=torch.zeros(n, 4, 7), phase=torch.zeros(n), route=None,
                           foot_support=lambda force: force, contact=torch.zeros(n, 4),
                           before=(pose, yaw))


@torch.no_grad()
def test_first_support_apart_from_teacher_world_reference(geometry, monkeypatch):
    import t1

    n = 4  # chosen, blind, numerical reset, second traversal
    model = JointStudent(sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True).eval()
    model.enable_candidates(3.2, locked=True)
    state = model.initial(n)
    inc = torch.tensor([[.02, 0., 0.]]).repeat(n, 1)
    legs = _legs(n, geometry)
    observer = LandingObserver(legs)
    pending = torch.tensor([True, True, True, False])
    zeros = torch.zeros(n, dtype=torch.bool)
    geometry.advance = lambda phase: phase
    geometry.feet = lambda after: after
    geometry.gait = SimpleNamespace(clock=lambda phase: (torch.tensor([False, True, True, False]).repeat(n, 1),))
    for t in range(4):
        p, centres, slots = _observations(torch.full((n,), t * .064), inc)
        slots[1].zero_()
        sensors = torch.cat((p, torch.zeros(n, 5)), -1)
        read = slots.flatten(1)
        lock = model._candidate_state(state)
        *_, updated = model.candidates.locked(torch.zeros(n, model.actor.memory_dim), sensors, read, inc, lock)
        lock.copy_(updated)
        model._split_action_state(state)[0][:, -3:].copy_(inc)
        model.foot_memory.cached(state).copy_(read)
        if t == 0:
            world = legs.before[0][:, None, :2] + centres @ legs.before[1][:, :2, :2].mT
            # A toy five cm forward at each query centre clears the front
            # disk but cuts into the rear wheel. Other cells remain legal.
            geometry.toys = [SimpleNamespace(kind="cylinder", a=.01, b=.01, x=x, y=y + .05)
                             for x, y in world[0].tolist()]
            plan = legs.held.clone()
            plan[..., :2] = world + torch.tensor([.01, 0.])
            plan[..., 2] = 1.
            monkeypatch.setattr(t1, "world_reference", SimpleNamespace(prepare=lambda *a, **kw: plan), raising=False)
        else:
            # The issued lock moves relative to the body. Compare to lift-time
            # world coordinates even when the base and odometer disagree.
            legs.before = (legs.before[0] + .1, legs.before[1])
        snapshot = state.clone()
        observer.capture(model, state, p)
        torch.testing.assert_close(state, snapshot)
        after = world.clone()
        after[:, 0, 0] += .02
        after[:, 3, 0] += .08
        if t == 3:
            after += .5  # contact bounce cannot overwrite a measured touchdown
        legs.info = dict(goal=zeros, fall=zeros, outside=zeros, timeout=zeros,
                         numeric_reset=torch.tensor([False, False, True, False]))
        support = torch.full((n, 4), t % 2 == 1)
        legs.info.update(observer(legs, after, support, ~support))
        observer.record(legs.info, pending)

    result = observer.report()
    assert result["candidate_lift_count"] == 4
    assert result["candidate_safe_available_rate"] == 1.
    assert result["candidate_supported_safe_rate"] == .25
    assert result["candidate_selected_rate"] == result["candidate_safe_selected_rate"] == .5
    assert result["candidate_touchdown_count"] == 2
    assert result["candidate_touchdown_coverage"] == 1.
    assert result["candidate_touchdown_error_cm"] == pytest.approx(5.)
    assert result["landing_observed_count"] == 4
    assert result["landing_observed_error_cm"] == pytest.approx(4.)
    front, rear = (result["landing_by_leg"][k] for k in ("FL", "RR"))
    assert front["candidate_safe_selected_rate"] == 1.
    assert rear["candidate_safe_selected_rate"] == 0.
    assert front["candidate_touchdown_error_cm"] == pytest.approx(2.)
    assert rear["candidate_touchdown_error_cm"] == pytest.approx(8.)
    assert rear["landing_unsafe_count"] == 2 and front["landing_unsafe_count"] == 0
    assert result["landing_by_leg"]["RL"]["candidate_safe_selected_rate"] is None
    json.dumps(result, allow_nan=False)


def test_ablation_omits_unmeasured_choices_and_summary_pools_counts():
    legs = _legs(1, SimpleNamespace())
    observer = LandingObserver(legs)
    for model in (SimpleNamespace(), SimpleNamespace(candidates=SimpleNamespace(ablate=True, state_size=12))):
        observer.capture(model, None, None)
        assert "candidate_lift_count" not in observer.report()

    def row(n, chosen, safe, cm):
        observer.totals[0] = torch.tensor([n, n * cm, n, 0])
        stats = torch.zeros(4, 7)
        stats[0] = torch.tensor([n, n, safe, chosen, safe, chosen, chosen * cm])
        observer.candidates = SimpleNamespace(flush=lambda: None, totals=stats)
        return observer.report()

    rows = [row(1, 1, 1, 1.), row(4, 3, 0, 5.), row(2, 0, 0, 7.)]
    summary = diagnostic_summary(rows)
    assert summary["candidate_safe_selected_rate"] == .25
    assert summary["candidate_touchdown_error_cm"] == 4.
    assert summary["landing_by_leg"]["FL"]["landing_observed_error_cm"] == 5.
    assert summary["landing_by_leg"]["FL"]["candidate_selected_rate"] == 4 / 7
    assert diagnostic_summary(rows + [{}]) == {}
    assert diagnostic_summary([]) == {}
