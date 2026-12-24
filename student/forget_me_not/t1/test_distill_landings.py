"""Support edges, world targets and independent student evaluation on CPU."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from .distill_fk import foot_loss, landing_loss, trajectory_weights


def _isolated(name):
    # Import the actual collection logic without caching fake Lab dependencies.
    spec = spec_from_file_location(__package__ + "." + name, Path(__file__).with_name(name + ".py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_joint_control_support_is_independent_of_toy_hits(monkeypatch):
    import t1

    for name, members in {
        "qyro_t1.lab_env": dict(LabEnv=object), "qyro_t1.leg_control": dict(LegControl=object),
        "t1.sim": dict(SUBSTEPS=5), "t1.course": dict(FINISH=2.9),
    }.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**members))
    monkeypatch.setattr(t1, "leg_ik", None, raising=False)
    monkeypatch.setattr(t1, "world_reference", None, raising=False)
    monkeypatch.setattr(t1, "waypoints", SimpleNamespace(advance=lambda *a, **kw: None), raising=False)
    control = _isolated("distill_env").JointControl
    sample = torch.zeros(1, 13, 4)
    sample[0, 0, 2] = 50.  # front foot on the floor
    sample[0, 1, 3] = sample[0, 3, 3] = 1.  # lateral toy hits, no support
    sample[0, 2:, 2] = 25.  # only RL has force on the bottom sector

    def finish(forces, substeps):
        assert substeps == 5
        torch.testing.assert_close(forces, sample[..., :3] / 5.)
        return torch.tensor([[1., 0., 1., 0.]]), {}

    task = SimpleNamespace(advance=lambda p: p, half_width=1., finish_lead_m=.15, fan_fov_deg=112)
    state = (torch.tensor([[0., 0., .4]]), torch.eye(3)[None], None, None, torch.zeros(1, 14))
    legs = SimpleNamespace(accum=0., sample_forces=lambda: sample, state=lambda: state, before=state,
                           _env=SimpleNamespace(episode_length_buf=torch.zeros(1), max_episode_length=10),
                           task=task, phase=torch.zeros(1), route=None, actuated=torch.arange(12), rear_limit=-.30,
                           episodes=SimpleNamespace(finish_step=lambda dx: dict()), adaptive_labels=True,
                           wheel_labels=SimpleNamespace(finish_step=finish), _leg_peaks=None, foot_observer=None,
                           foothold_labels=False, terrain_labels=False, contact_labels=False,
                           qpos=torch.zeros(1, 21), qvel=torch.zeros(1, 20))
    legs.foot_support = lambda forces: control.foot_support(legs, forces)
    control.finish_step(legs)
    assert legs.info["foot_contact"].tolist() == [[True, False, True, False]]
    state[0][0, 0] = -.50
    assert control.finish_step(legs).all() and legs.info["outside"].all()
    legs.rear_limit = torch.tensor([-.80])
    assert not control.finish_step(legs).any()
    state[0][0, 0] = -.801
    assert control.finish_step(legs).all() and legs.info["outside"].all()
    state[0][0, 0] = 3.11
    assert not control.finish_step(legs).any()
    legs._env.episode_length_buf.fill_(10)
    assert control.finish_step(legs).all() and legs.info["timeout"].all()
    state[0][0, 0] = 3.13
    assert control.finish_step(legs).all() and legs.info["goal"].all() and not legs.info["timeout"].any()


@pytest.mark.parametrize("precision", [False, True])
def test_world_target_survives_ppo_without_precontact_focus(precision):
    valid = torch.ones(3, 1, dtype=torch.bool)
    swing = torch.zeros(3, 1, 4, dtype=torch.bool)
    swing[0, 0, 0] = True
    support = torch.zeros_like(swing)
    support[2, 0, 0] = True  # one control tick later than scheduled
    teacher = torch.zeros(3, 1, 12)
    command = teacher.clone().requires_grad_()
    miss = torch.zeros(3, 1, 4, 2)
    miss[1, 0, 0, 0] = .02
    miss[2, 0, 0, 1] = .05
    batch = dict(valid=valid, swing=swing, adaptive_distill=valid, takeover=~valid,
                 teacher=teacher, measured_q=teacher, foothold_valid=torch.ones_like(swing),
                 foot_contact=support, landing_rotation=torch.eye(3)[:2].repeat(3, 1, 1, 1),
                 landing_error_world=miss)
    weights = trajectory_weights(batch, valid[:-1], 3)
    trajectory = tuple(weights[key] for key in ("fk_swing_weight", "fk_edge_weight", "fk_measured_miss"))
    loss, stats = foot_loss(command, teacher, valid, swing, valid.float() if precision else None,
                            trajectory=trajectory, reference=weights["fk_reference"], landing=dict(batch, **weights))
    assert ("fk_loss" in stats) == precision
    assert stats["landing_observed_count"] == 1
    assert stats["landing_observed_sum_cm"].item() == pytest.approx(5.)
    assert loss.item() == pytest.approx(.5 * stats["landing_plan_loss"].item())
    loss.backward()
    assert command.grad[1, 0, :3].abs().sum() > 0.
    assert not command.grad[[0, 2]].any()


def test_landing_edges_across_collect_and_lane_splits(monkeypatch):
    monkeypatch.setitem(sys.modules, __package__ + ".distill_camera", SimpleNamespace(ToyCamera=object))
    rollout = _isolated("distill_rollout")
    monkeypatch.setattr(rollout, "_physical_dr", lambda legs: {})
    n = 10
    off = torch.zeros(n, dtype=torch.bool)
    info = dict(goal=off, fall=off, outside=off, timeout=off, numeric_reset=off,
                episode_toy_events=off.long(), episode_peak_toy_force_n=off.float())
    legs = SimpleNamespace(info=info, did_reset=True, dynamics=SimpleNamespace(intensity=torch.ones(n)))
    env = SimpleNamespace(legs=legs, num_envs=n, device="cpu", resident_mix=True, rejected={6})
    stream = rollout.Stream(env, None, None, 1, None)
    stream.state = torch.zeros(n, 2)
    stream.camera = SimpleNamespace(visual=None)

    def step(tick, beta):
        contact = torch.zeros(n, 4, dtype=torch.bool)
        contact[:, 0] = tick % 2 == 1
        contact[1, 0] = True  # already supported
        valid, done, takeover = ~off, off.clone(), off.clone()
        q = torch.zeros(n, 12)
        if tick == 0:
            valid[2], done[3], takeover[4], q[5, 0] = False, True, True, torch.nan
        if tick == 1:
            valid[7], takeover[8], done[9] = False, True, True  # terminal touchdown counts
        stream.reset, stream.takeover = done, takeover
        miss = torch.zeros(n, 4, 2)
        miss[:, 0, 0] = torch.arange(1, n + 1) * .01
        return dict(valid=valid, done=done, takeover=takeover, teacher=torch.zeros_like(q), measured_q=q,
                    foot_contact=contact, foothold_valid=torch.ones_like(contact), swing=~contact,
                    landing_rotation=torch.eye(3)[:2].repeat(n, 1, 1), landing_error_world=miss)

    stream._step = step

    def collect(tick):
        _, batch, _ = stream.collect(1, tick, 0.)
        batch["adaptive_distill"] = batch["valid"]
        batch.update(trajectory_weights(batch, batch["valid"][:-1], n))
        return batch

    assert not collect(0)["landing_observed"].any()
    env.rejected.clear()
    batch = collect(1)
    assert batch["landing_observed"].nonzero().tolist() == [[0, 0, 0], [0, 9, 0]]
    for rows, count, cm in [(slice(None), 2, 11.), ([0, 1, 2], 1, 1.), (slice(3, None), 1, 10.)]:
        chunk = {key: value[:, rows] for key, value in batch.items()}
        loss, stats = landing_loss(chunk["fk_reference"], chunk)
        assert loss == 0 and stats["landing_observed_count"] == count
        assert stats["landing_observed_sum_cm"].item() == pytest.approx(cm)
    collect(2)
    stream.start_layout(2, None)
    assert not collect(3)["landing_observed"].any()


def test_eval_uses_private_lock_and_only_first_traversal(monkeypatch):
    import t1

    monkeypatch.setitem(sys.modules, __package__ + ".distill_camera", SimpleNamespace(ToyCamera=object))
    cls = _isolated("distill_rollout").Stream
    stream = cls.__new__(cls)
    stream.teacher = None
    stream.model = SimpleNamespace(adaptive_distill=True)
    stream.reset = torch.ones(3, dtype=torch.bool)
    legs = SimpleNamespace(task=SimpleNamespace(feet=lambda state: state), held=torch.zeros(3, 4, 7),
                           contact=torch.ones(3, 4), phase=torch.zeros(3), route=None, foot_observer=None,
                           before=(None, torch.eye(3).repeat(3, 1, 1)), foot_support=lambda forces: forces)
    stream.env = SimpleNamespace(legs=legs, max_episode_length=4)
    steps = []
    legs.task.advance = lambda phase: phase
    legs.task.gait = SimpleNamespace(clock=lambda phase: (torch.full((3, 4), len(steps) % 2 == 0),))


    def prepare(task, before, phase, held, route):
        assert before is legs.before and held.data_ptr() != legs.held.data_ptr()
        assert held[0, 0, 2] == int(len(steps) > 1)
        plan = held.clone()
        plan[..., 2] = 1.
        plan[:, 1:, 2] = -1.  # blocked goals
        return plan

    monkeypatch.setattr(t1, "world_reference", SimpleNamespace(prepare=prepare), raising=False)

    def step(*args):
        tick = len(steps)
        steps.append(tick)
        support = torch.full((3, 4), tick in (1, 3))
        after = torch.zeros(3, 4, 3)
        after[:, 0, 0] = torch.tensor([.01, .03, .8])
        stream.reset = torch.tensor([tick == 1, tick == 3, tick == 1])
        empty = torch.zeros(3, dtype=torch.bool)
        legs.info = dict(goal=stream.reset, fall=empty, outside=empty, timeout=empty,
                         numeric_reset=torch.tensor([False, False, tick == 1]),
                         episode_toy_events=empty.long(), episode_peak_toy_force_n=empty.float())
        if legs.foot_observer is not None:
            legs.info.update(legs.foot_observer(legs, after, support, ~support))
        return {}

    stream._step = step
    stream.evaluate()
    assert stream.landing["landing_observed_count"] == 3
    assert stream.landing["landing_observed_error_cm"] == pytest.approx(7. / 3.)
    assert not legs.held.any() and legs.contact.all() and legs.foot_observer is None
    stream.teacher, stream.model = object(), None
    steps.clear()
    stream.evaluate()
    assert stream.landing is None


def _swing_batch(ticks=8, lanes=1):
    valid = torch.ones(ticks, lanes, dtype=torch.bool)
    contact = torch.zeros(*valid.shape, 4, dtype=torch.bool)
    q = torch.zeros(*valid.shape, 12)
    return dict(valid=valid, done=~valid, takeover=~valid, adaptive_distill=valid, swing=contact.clone(),
                foot_contact=contact, measured_q=q, teacher=q, landing_command=q,
                landing_delay_ticks=torch.zeros_like(valid, dtype=torch.long),
                landing_error_world=torch.zeros(*valid.shape, 4, 2), foothold_valid=~contact,
                landing_rotation=torch.eye(3)[:2].repeat(ticks, lanes, 1, 1))


def test_one_observation_per_leg_swing_with_bounce_and_missed_plans():
    from .distill_fk import landing_carry
    b = _swing_batch()
    b["swing"][:5] = True
    b["foot_contact"][1:6:2] = True
    b["foot_contact"][:, :, 3] = False  # never supported
    b["foothold_valid"][1, :, 2] = False  # invalid plan on first impact, later chatter cannot rescue
    b["done"][-1] = True
    landing_carry(b)
    assert b["landing_observed"].nonzero().tolist() == [[1, 0, 0], [1, 0, 1]]
    assert b["landing_expected"].sum() == 4
    assert b["landing_expected"][-1, 0, 3] == 1


@pytest.mark.parametrize("ticks,credited", [(0, [2]), (2, [1, 2]), (5, [1])])
def test_late_touch_gives_bounded_gradient_to_last_executed_swing(ticks, credited):
    b = _swing_batch()
    b["swing"][1:3, :, 0] = True
    b["foot_contact"][4:, :, 0] = True
    b["landing_error_world"][4, :, 0, 0] = .10  # 10 cm miss, one control tick late
    b["landing_delay_ticks"].fill_(ticks)
    b["landing_command"].requires_grad_()
    b["landing_error_world"].requires_grad_()
    w = trajectory_weights(b, b["valid"][:-1], len(b["valid"]))
    pred = w["fk_reference"].clone().requires_grad_()
    loss, metrics = landing_loss(pred, dict(b, **w))
    assert metrics["landing_unsafe_count"] == metrics["landing_expected_count"] == 1
    assert metrics["landing_plan_loss"] == 0 and metrics["landing_correction_loss"] > 0
    assert (pred - w["landing_target"]).norm(dim=-1).max().item() == pytest.approx(.02)
    loss.backward()
    assert pred.grad.nonzero().tolist() == [[t, 0, 0, 0] for t in credited]
    assert (pred.grad[credited, 0, 0, 0] > 0).all()  # descend toward negative X
    assert b["landing_command"].grad is None and b["landing_error_world"].grad is None


def test_no_impact_credit_across_reset_takeover_or_new_lift():
    b = _swing_batch(lanes=4)
    b["swing"][:2, :, 0] = True
    b["swing"][4, :, 0] = True
    b["done"][2, 0] = True
    b["takeover"][2, 1] = True
    b["valid"][2, 2] = False
    b["foot_contact"][5, :, 0] = True
    b["landing_error_world"][5, :, 0, 0] = .03
    w = trajectory_weights(b, b["valid"][:-1] & b["valid"][1:] & ~b["done"][:-1], 32)
    assert not w["landing_credit_weight"][:4].any()
    assert w["landing_credit_weight"][4, :, 0].gt(0).all()
    assert w["landing_expected"].sum() == 8
    assert w["landing_observed"].sum() == 4


def test_bounce_after_rollout_boundary_never_rearms_same_swing():
    from .distill_fk import landing_carry
    first = _swing_batch(ticks=3)
    first["swing"][:, :, 0] = True
    first["foot_contact"][1, :, 0] = True
    second = _swing_batch(ticks=4)
    second["landing_initial_air"] = landing_carry(first)
    second["swing"][[0, 2], :, 0] = True
    second["foot_contact"][[0, 3], :, 0] = True
    landing_carry(second)
    assert first["landing_observed"].sum() == 1
    assert second["landing_observed"].nonzero().tolist() == [[3, 0, 0]]


def test_no_corrective_gradient_for_unexecuted_or_conflicting_student_commands():
    b = _swing_batch(lanes=4)
    b["swing"][1:4, :, 0] = True
    b["foot_contact"][4:, :, 0] = True
    b["landing_error_world"][4, :, 0, 0] = .10
    b["takeover"][:, 0] = True
    b["foothold_valid"][:, 1, 0] = False
    b["plan_consistent"] = torch.ones_like(b["swing"])
    b["plan_consistent"][:, 2, 0] = False
    b["landing_command"][:, 3] = torch.nan
    w = trajectory_weights(b, b["valid"][:-1], 32)
    assert not w["landing_credit_weight"].any()
    assert torch.isfinite(w["landing_target"]).all()
    assert not w["landing_weight"][:, 1:3].any()
