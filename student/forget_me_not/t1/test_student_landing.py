"""Student-only landing credit, world-frame carry and measured PPO costs."""
from types import SimpleNamespace

import pytest
import torch

from . import student_landing
from .candidate_labels import label_rollout
from .distill_touchdown import credit_targets, landing_carry
from .mix_i import impact_costs
from .test_candidate_lock import _observations
from .test_candidate_risk import geometry  # noqa: F401
from .test_distill_landings import _swing_batch


def _student_batch(n=1):
    b = _swing_batch(ticks=6, lanes=n)
    b["swing"][:3, :, 0] = True
    b["foot_contact"][3::2, :, 0] = True  # physical landing and a later bounce
    lift = torch.zeros_like(b["swing"])
    lift[0, :, 0] = True
    lock = torch.zeros(6, n, 4, 3)
    lock[:, :, 0] = torch.tensor([.1, -.2, .7])
    lock[1:, :, 0, :2] += .2  # simulate drift in later body-relative estimates
    pose = torch.tensor([1., 2., 0., .9, .01, 0., 0.]).repeat(6, n, 1)
    pose[1:, :, :2] += 1.
    # Lift yaw +90 degrees, so S=(1.2, 2.1). A-S=(.03,0), A-T=(0,.04).
    measured = torch.tensor([1.23, 2.1]).repeat(6, n, 4, 1)
    b["landing_error_world"][..., 1] = .04
    b.update(point_lift=lift.clone(), liftoff=lift, point_lock=lock.flatten(-2),
             measured_world_xy=measured, point_index=torch.full(lift.shape, 24, dtype=torch.uint8),
             candidate_visible=torch.ones(*lift.shape, 49, dtype=torch.int8),
             candidate_clear=torch.ones(*lift.shape, 49, dtype=torch.bool),
             leg_toy_peak_n=torch.zeros_like(lift, dtype=torch.float))
    return b, pose


def test_pre_step_anchor_support_credit_and_paired_metrics():
    b, pose = _student_batch(2)
    b["foothold_valid"][:, 1] = False
    b["landing_error_world"][:, 1] = torch.nan
    pose.requires_grad_()
    b["point_lock"].requires_grad_()
    _, counts = student_landing.anchor(b, pose, None)
    landing_carry(b)
    assert counts["student_landing_safe_count"] == 2
    assert b["student_landing_observed"].nonzero().tolist() == [[3, 0, 0], [3, 1, 0]]
    assert not b["student_landing_error_world"].requires_grad
    assert not b["student_landing_valid"][4:].any()
    assert b["landing_credit_tick"][:, 1, 0].tolist() == [3, 3, 3, -1, -1, -1]
    _, weight, goal = credit_targets(b, lambda q: q.unflatten(-1, (4, 3)))
    assert weight[2, :, 0].eq(1.).all()
    torch.testing.assert_close(goal[2, :, 0, 0], torch.full((2,), -.02))
    cost = impact_costs(b)["touchdown"]
    assert cost.count_nonzero() == 2
    torch.testing.assert_close(cost[3], torch.full((2,), .024))
    stats = {k: v.item() for k, v in student_landing.metrics(b).items()}
    student_landing.normalize_metrics(stats)
    assert stats["student_landing_observed_count"] == 2 and stats["landing_paired_count"] == 1
    for key, cm in (("student_landing_error_cm", 3.), ("landing_paired_as_cm", 3.),
                    ("landing_paired_at_cm", 4.), ("landing_paired_st_cm", 5.)):
        assert stats[key] == pytest.approx(cm, abs=.0001)


def test_same_world_point_across_rollouts_and_no_resurrection():
    b, pose = _student_batch(3)
    b["done"][1, 1] = True
    b["point_lock"][1, 2, 2] = 0.  # expired
    first, second = ({k: v[part] for k, v in b.items()} for part in (slice(2), slice(2, None)))
    carry, _ = student_landing.anchor(first, pose[:2], None)
    second["landing_initial_air"] = landing_carry(first)
    student_landing.anchor(second, pose[2:], carry)
    landing_carry(second)
    assert second["student_landing_observed"].nonzero().tolist() == [[1, 0, 0]]
    assert second["student_landing_error_world"][1, 0, 0, 0].item() == pytest.approx(.03, abs=1.e-6)
    assert second["landing_credit_tick"][0, :, 0].tolist() == [1, -1, -1]


def test_no_fallback_to_teacher_or_credit_for_rejected_lifts():
    b, pose = _student_batch(10)
    b["candidate_visible"][0, 0, 0, 24] = 0
    b["candidate_visible"][0, 1, 0, 24] = -1
    b["candidate_clear"][0, 2, 0, 24] = False
    b["valid"][1, 3] = False
    b["takeover"][0, 4] = True
    b["point_lift"][0, 5] = False
    b["done"][3, 6] = True
    b["measured_world_xy"][3, 7] = torch.nan
    pose[0, 8, :2] = torch.nan
    b["point_lock"][0, 9] = torch.nan
    b["leg_toy_peak_n"][3, 2, 2] = 180.
    _, counts = student_landing.anchor(b, pose, None)
    landing_carry(b)
    assert counts["student_landing_unsafe_count"] == 1
    assert not b["student_landing_observed"].any()
    assert b["landing_credit_tick"].eq(-1).all()
    costs = impact_costs(b)
    assert not costs["touchdown"].any()
    assert costs["unsafe_choice"].nonzero().tolist() == [[0, 2]]
    assert costs["unsafe_choice"][0, 2].item() == pytest.approx(.08)
    assert costs["rear_contact"][3, 2] > 0 and costs["impact_excess"][3, 2] > 0
    stats = {k: v.item() for k, v in student_landing.metrics(b).items()}
    student_landing.normalize_metrics(stats)
    assert stats["student_landing_error_cm"] is None and stats["landing_paired_st_cm"] is None


def test_real_footprint_geometry_rejects_rear_wheel_only(geometry):
    b, pose = _student_batch()
    p, centres, slots = _observations(torch.arange(6)[:, None] * .064, pose[..., -3:])
    xy = centres[0, 0] @ torch.tensor([[0., 1.], [-1., 0.]]) + pose[0, 0, :2]
    geometry.toys = [SimpleNamespace(kind="cylinder", a=.01, b=.01, x=x, y=y+.05)
                     for x, y in xy.tolist()]
    b.update(proprio=p, query_pose=pose, foot_read=slots.flatten(2), fresh=~b["valid"],
             candidate_world=xy.expand(6, 1, 4, 2))
    b["point_lift"][0, 0, 3] = True
    b["swing"][:3, :, 3] = True
    b["foot_contact"][3:, :, 3] = True
    held = b["point_lock"].unflatten(-1, (4, 3))
    held[..., 2] = 1.
    held[0, :, :, :2] = centres[0]
    label_rollout(b, geometry, 3.2, locked=True)
    _, counts = student_landing.anchor(b, pose, None)
    landing_carry(b)
    assert counts["student_landing_safe_count"] == counts["student_landing_unsafe_count"] == 1
    assert b["student_landing_observed"].nonzero().tolist() == [[3, 0, 0]]
    assert b["student_landing_unsafe"].nonzero().tolist() == [[0, 0, 3]]


def test_control_metrics_do_not_modify_credit_or_ppo():
    reference, _ = _student_batch(2)
    control, pose = _student_batch(2)
    for b in (reference, control):
        b["foothold_valid"][:, 1] = False
        b["candidate_clear"][0, 0, 0, 24] = False
    landing_carry(reference)
    student_landing.anchor(control, pose, None)
    landing_carry(control, use_student=False)
    assert student_landing.metrics(control)["student_landing_observed_count"] == 1
    student_landing.discard(control)
    assert not any(key.startswith("student_landing_") for key in control)
    assert torch.equal(control["landing_credit_tick"], reference["landing_credit_tick"])
    for key, value in impact_costs(reference).items():
        assert torch.equal(impact_costs(control)[key], value)
    goals = [credit_targets(b, lambda q: q.unflatten(-1, (4, 3))) for b in (reference, control)]
    assert all(torch.equal(x, y) for x, y in zip(*goals))


def test_early_support_before_planned_touchdown_is_credited_once():
    b, pose = _student_batch()
    b["foot_contact"][1, 0, 0] = True
    student_landing.anchor(b, pose, None)
    landing_carry(b)
    assert b["student_landing_observed"].nonzero().tolist() == [[1, 0, 0]]
    assert b["landing_credit_tick"][:, 0, 0].tolist() == [1, -1, -1, -1, -1, -1]
    assert impact_costs(b)["touchdown"].count_nonzero() == 1


@pytest.mark.parametrize("fade", [False, True])
def test_collection_logs_both_arms_with_only_fade_tracking_the_student(monkeypatch, geometry, fade):
    from . import distill_rollout as rollout

    monkeypatch.setattr(rollout, "_physical_dr", lambda legs: {})
    geometry.toys = []
    legs = SimpleNamespace(task=geometry, did_reset=False, dynamics=SimpleNamespace(intensity=torch.ones(1)))
    env = SimpleNamespace(legs=legs, device="cpu", num_envs=1, rejected=set(), resident_mix=True)
    stream = rollout.Stream(env, None, None, 1, None)
    stream.state = torch.zeros(1, 1)
    stream.fade_distill = fade
    stream.locked_candidates = True
    stream.ppo_lanes = torch.tensor([True])
    stream.camera = SimpleNamespace(visual=None)
    stream.model = SimpleNamespace(foot_memory=SimpleNamespace(frequency=3.2))
    b, pose = _student_batch()
    p, centres, slots = _observations(torch.arange(6)[:, None] * .064, pose[..., -3:])
    held = b["point_lock"].unflatten(-1, (4, 3))
    held[0, :, :, :2] = centres[0]
    target = centres[0, 0] @ torch.tensor([[0., 1.], [-1., 0.]]) + pose[0, 0, :2]
    b["measured_world_xy"][:] = target
    b.update(proprio=p, query_pose=pose, foot_read=slots.flatten(2), fresh=~b["valid"],
             candidate_world=target.expand(6, 1, 4, 2), reward=torch.zeros(6, 1),
             ppo_lane=b["valid"], point_active=b["point_lift"])
    off = torch.tensor([False])
    legs.info = dict(goal=off, fall=off, outside=off, timeout=off, numeric_reset=off,
                     episode_toy_events=off.long(), episode_peak_toy_force_n=off.float())

    def step(tick, beta):
        stream.reset = off
        return {key: value[tick] for key, value in b.items()}

    stream._step = step
    _, batch, stats = stream.collect(6, 0, 0.)
    assert stats["domain"]["student_landing_observed_count"] == 1
    assert stats["domain"]["student_landing_error_cm"] == pytest.approx(0., abs=1.e-5)
    assert ("student_landing_valid" in batch) == fade
    # T is 4 cm from perfect A=S. Baseline pays this cost; fade does not.
    assert batch["reward"].sum().item() == pytest.approx(0. if fade else -.032, abs=1.e-6)
