"""Fast Isaac Lab teacher registration, geometry, objective and speed profiles."""
from types import SimpleNamespace
import sys

import pytest
import torch

from t1.contact_geometry import precision_reward
from t1.gait import gait_settings, teacher_clock_matches
from t1.task import Task
from t1.waypoints import FanSampler
from tools import strict_timed, waypoint_trial as trial


def test_registration_and_clock_resume(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(strict_timed, "train", lambda args, *_: seen.append(args))
    def command(name, *flags):
        monkeypatch.setattr(sys, "argv", ["strict_timed", "--lab-task", name, "--seconds", "5",
                                          "--device", "cpu", "--out", str(tmp_path / (name + "-".join(flags))), *flags])
        strict_timed.main()
        return seen[-1]
    args = command("trot-waypoint-c-dr")
    assert args.gait == "trot-precision" and args.teacher_speed_cap == 1. and args.adaptive_speed
    assert args.event_weight == 3.75 and args.precision_weight == .25
    assert args.dr_profile == "deploy" and args.physics_wm == "timed"
    assert args.fan_fov_deg == 112 and args.finish_lead_m == .15 and args.toy_shapes == "rich"
    assert [trial.speed_for_layout(.6, 1., 3, i, gait="trot-precision") for i in (0, 2, 3, 6, 12)] == [.6, .6, .8, 1., 1.]
    assert [trial.speed_for_layout(.2, .5, 2, i, gait="cat-smooth") for i in (0, 2, 4, 6)] == [.2, .3, .4, .5]
    args = command("cat-waypoint-c-dr", "--teacher-speed", ".5", "--adaptive-speed", "--precision-weight", ".25")
    assert args.gait == "cat-smooth" and args.teacher_speed_cap == .5 and args.adaptive_speed
    for name, speed in (("cat-waypoint-c-dr", "1.1"), ("trot-waypoint-c-dr", ".5")):
        with pytest.raises(SystemExit):
            command(name, "--teacher-speed", speed)
    record = dict(teacher_speed=.8, teacher_speed_cap=1., speed_ramp_windows=5,
                  adaptive_speed=False, fan_fov_deg=60, finish_lead_m=0., toy_shapes="classic")
    obj = SimpleNamespace(lab_task=trial.LAB_TROT_TASK)
    trial.configure_teacher(obj, dict(record=record))
    assert obj.teacher_speed_cap == 1 and obj.speed_ramp_windows == 5 and not obj.adaptive_speed
    obj.teacher_speed = .8
    with pytest.raises(ValueError, match="resume"):
        trial.configure_teacher(obj, dict(record=record))


@pytest.mark.parametrize("speed", [.20, .30, .40, .50, .60, .80, 1.])
def test_reference_and_touchdown_frames(speed):
    name = "cat-smooth" if speed <= .5 else "trot-precision"
    cfg = gait_settings(name, teacher_speed=speed)
    assert teacher_clock_matches(cfg)
    assert not teacher_clock_matches(dict(cfg, frequency=cfg["frequency"] * 1.1))
    if speed == .20:
        assert cfg == gait_settings("cat-smooth")
    task = Task(toys=0, **cfg)
    g = task.gait
    assert (1. - g.duty) / g.hz / .020 >= 5.99
    assert speed * g.duty / g.hz <= g.stride + 1.e-6
    phase = torch.arange(1000) / 1000.
    assert torch.isfinite(g.reference(phase)).all()
    stance = g.clock(phase)[0]
    if speed > .50:
        assert torch.equal(stance[:, 0], stance[:, 3]) and torch.equal(stance[:, 1], stance[:, 2])
        assert (stance.sum(1) >= 2).all()
    else:
        assert (stance.sum(1) >= 3).all()


def test_precision_is_local_and_requires_legal_clean_loaded_placement():
    plan = torch.zeros(9, 4, 7)
    plan[:, 0, 2] = 1.
    plan[3, 0, 2], plan[4, 0, 6] = -1., -1.
    err = torch.tensor([.01, .02, .05] + [.01] * 6, requires_grad=True)
    x = err[:, None].expand(-1, 4)
    c = torch.ones_like(x)
    support = c.clone()
    hit = torch.zeros_like(c, dtype=torch.bool)
    ik = ~hit
    c[5], support[6], hit[7], ik[8] = 0., .3, True, False
    r = precision_reward(x, plan, c, torch.ones_like(x), support, hit, ik)
    assert r[0] > r[1] > r[2] > 0 and r[1] == .5 and r[3:].eq(0).all()
    grad, = torch.autograd.grad(r.sum(), err)
    assert (grad[:3] < 0).all() and grad[3:].eq(0).all()


@pytest.mark.parametrize("name", ["trot-precision", "cat-smooth"])
def test_pace_modulates_lead_and_reward_without_moving_goal(name):
    task = Task(toys=0, **gait_settings(name, teacher_speed=1.), waypoint_mode="fan", adaptive_speed=True)
    p = torch.tensor([[3.11, 0., .38]]).repeat(3, 1)
    r = torch.eye(3).expand(3, -1, -1)
    route = FanSampler(101, True, "cpu").initial((p, r))
    route[:, 2] = torch.tensor([0., .7, 1.1])
    rate = task.commanded_speed(p, r, route)
    assert rate[0] == 1. and rate[2] == .5 and rate[0] > rate[1] > rate[2]
    phase = task.gait.start_phase + torch.tensor([.04] * 3)
    chosen = task.aim(p, r, phase, pace=rate)
    assert chosen[0, 0, 0] > chosen[2, 0, 0]
    z, q, a = torch.zeros_like(p), task.home.expand(3, -1), torch.zeros(3, 12)
    before = p, r, z, z, q, q * 0
    end = p.clone()
    end[:, 0] = torch.tensor([3.119, 3.12, 3.121])
    c = torch.ones(3, 4)
    _, done, _, info = task.reward(before, (end, *before[1:]), a, a, phase, c, c, route=route)
    assert done.tolist() == [False, False, True]
    torch.testing.assert_close(info["pace_mps"], rate)
    task.landing_clearance.gap = lambda *args: torch.zeros(3, 4)
    torch.testing.assert_close(task.commanded_speed(p, r, route), torch.full((3,), .5))
