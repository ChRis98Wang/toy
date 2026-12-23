"""Fast Cat clock, reward and transfer contracts. Runs without private MJCF."""
from dataclasses import asdict
import sys
from types import SimpleNamespace

import pytest
import torch

from qyro_t1.curriculum import ContactCurriculum
from t1.gait import CAT_CLOCKS, SmoothCat, PrecisionTrot, gait_settings, teacher_clock_matches
from t1.gait_cost import coordination_cost, speed_error
from tools import strict_timed, waypoint_trial as trial


def cat(speed):
    config = gait_settings("cat-smooth", teacher_speed=speed)
    assert teacher_clock_matches(config)
    config.pop("gait")
    return SmoothCat("cpu", **config)


@pytest.mark.parametrize("speed", [.6, .7, .8, .9, 1.])
def test_fast_cat_staggers_diagonals_and_preserves_reach(speed):
    g = cat(speed)
    assert g.diagonal_overlap and (1 - g.duty) / g.hz >= .12
    assert speed * g.duty / g.hz <= g.stride <= .19
    phase = (torch.arange(10000) + .5) / 10000
    stance = g.clock(phase)[0]
    assert g.clock(g.start_phase + torch.tensor([0., .5]))[0].all()
    assert (stance.sum(-1) >= 2).all()
    two = stance[stance.sum(-1) == 2]
    assert len(two) > 0 and torch.equal(two[:, :2], two[:, 2:].flip(1))
    # Four distinct onsets. From the RL swing: RL -> FL -> RR -> FR.
    lifting = stance.roll(1, 0) & ~stance
    assert lifting.nonzero()[:, 1].tolist() == [0, 3, 1, 2]
    previous = cat(round(speed - .1, 1))
    # No quarter-cycle jump in phase-conditioned Actor, FPM or WM inputs.
    change = g.shifts - previous.shifts
    assert change[:2].eq(0).all() and change[2:].abs().max() <= .04001
    assert torch.equal(stance.roll(5000, 0), stance[:, [1, 0, 3, 2]])
    touchdown = g.touchdown_phases()
    assert not g.clock(touchdown - .0001)[0].diagonal().any()
    assert g.clock(touchdown + .0001)[0].diagonal().all()

    def step_delta(gait):
        q = gait.reference(phase)
        assert torch.isfinite(q).all()
        return (gait.reference(phase + .02 * gait.hz) - q).abs().max()
    assert step_delta(g) <= step_delta(cat(.5))
    expected = g.contact_clock(phase)[0]
    assert coordination_cost(g, expected, expected).max() < 1e-6
    assert (coordination_cost(g, expected, torch.zeros_like(expected)) > 0.).all()
    with pytest.raises(ValueError, match="registered"):
        SmoothCat("cpu", frequency=g.hz, duty=.76, speed=speed)


def test_cadence_ramps_do_not_cross_gaits_on_shared_speeds():
    def schedule(gait, start, cap, windows, n):
        return [trial.speed_for_layout(start, cap, windows, i, gait=gait) for i in range(n)]

    assert schedule("cat-smooth", .2, 1., 3, 30) == [s for s in CAT_CLOCKS for _ in range(3)] + [1.] * 3
    assert schedule("cat-smooth", .6, 1., 1, 5) == [.6, .7, .8, .9, 1.]
    assert schedule("trot-precision", .6, 1., 1, 5) == [.6, .8, 1., 1., 1.]
    assert schedule("cat-smooth", .2, 1., 0, 2) == [1., 1.]
    with pytest.raises(ValueError, match="ramp"):
        schedule("trot-precision", .2, 1., 1, 1)
    with pytest.raises(ValueError, match="ramp"):
        schedule("cat-smooth", .8, .7, 1, 1)


def test_fast_cat_speed_reward_has_room_and_corrective_gradients():
    velocity = torch.tensor([.2, .8, .85, 1., 1.2], requires_grad=True)
    target = torch.ones_like(velocity)
    error = speed_error(cat(1.), velocity, target)
    torch.testing.assert_close(error, torch.tensor([-.6, 0., 0., 0., .2]))
    grad, = torch.autograd.grad(error.square().sum(), velocity)
    assert grad[0] < 0 and grad[1:4].eq(0).all() and grad[4] > 0
    for gait in (cat(.2), cat(.5), PrecisionTrot("cpu")):
        torch.testing.assert_close(speed_error(gait, velocity, target), velocity - target)


@pytest.mark.parametrize("flag,value", [("--hard-hit-weight", "1"), ("--deadline-weight", "3")])
def test_fast_cat_transfer_keeps_course_and_risk(monkeypatch, tmp_path, flag, value):
    seen = []
    monkeypatch.setattr(sys, "argv", ["strict_timed", "--lab-task", trial.LAB_C_TASK, "--device", "cpu",
                                      "--seconds", "5", "--out", str(tmp_path), "--init-from", "lab_cat.pt",
                                      "--teacher-speed", "1.0", flag, value])
    monkeypatch.setattr(strict_timed, "train", lambda args, *_: seen.append(args))
    strict_timed.main()
    args = seen[0]
    assert args.adaptive_speed and args.speed_ramp_windows == 3 and args.teacher_speed_cap == 1.
    assert args.gait == "cat-smooth" and args.fpm_bootstrap == 0 and args.physics_wm == "timed"
    assert (args.risk_feedback, args.dr_profile, args.event_weight) == ("on", "deploy", 3.75)
    assert getattr(args, flag[2:].replace("-", "_")) == float(value)
    previous = ContactCurriculum(level=6, layout=271, streak=1, completed=1024, mode="progressive")
    old = dict(backend="isaaclab", lab_task=args.lab_task, contact_curriculum=asdict(previous),
               continue_on_contact=True, waypoint_mode="fan", toy_limit_n=.5,
               record=dict(seed=2271, actor_lr=1.e-5, risk_feedback="on", event_weight=3.75,
                           contact_cost_scale=1., gait_cost_scale=1., reward_profile="stable-progress"),
               learner=dict(physics_mode="timed", fpm_active=True, contact_risk={}, critic={}))
    course = trial.lab_c_course(old)
    assert course.current() == ("continue-80", 80, 2272)
    assert course.streak == course.completed == 0
    # Use the saved course origin even when resuming near the next speed boundary.
    resumed = SimpleNamespace(lab_task=trial.LAB_C_TASK)
    trial.configure_teacher(resumed, dict(record=dict(teacher_speed=.7, teacher_speed_cap=1.,
                                                     speed_ramp_windows=3, adaptive_speed=True)))
    assert resumed.adaptive_speed and resumed.teacher_speed_cap == 1. and resumed.speed_ramp_windows == 3
