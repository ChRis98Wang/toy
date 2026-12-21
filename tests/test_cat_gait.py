"""Clock, IK and placement invariants for the four-beat T1 experiment."""

import pytest
import torch

from qyro_t1.guidance import Guidance
from t1 import robot
from t1.gait import Cat, Trot
from t1.sim import create_model
from t1.task import Task


def test_four_beat_clock_and_mirrored_starts():
    gait = Cat("cpu")
    # Sample midpoints to avoid rounding ambiguity exactly at a transition.
    p = (torch.arange(4000) + 0.5) / 4000
    stance, wave, _ = gait.clock(p)
    assert (~stance).sum(0).tolist() == [770] * 4
    assert (stance.sum(1) >= 3).all()
    assert stance.all(1).sum() == 920
    assert gait.clock(torch.tensor([0.0, 0.5]))[0].all()
    lifting = stance.roll(1, 0) & ~stance
    assert lifting.nonzero()[:, 1].tolist() == [2, 0, 3, 1]
    assert torch.equal(stance.roll(2000, 0), stance[:, [1, 0, 3, 2]])
    assert wave[stance].abs().max() < 1e-6
    # Forefeet finish reaching before descent ends. Rear legs keep moving.
    stance, wave, progress = gait.clock(gait.touchdown_phases() - 0.05)
    assert not stance.diagonal().any()
    assert (wave.diagonal() > 0).all()
    assert (progress.diagonal()[:2] == 1).all() and (progress.diagonal()[2:] < 1).all()
    with pytest.raises(ValueError, match="overlapping"):
        Cat("cpu", duty=0.7)


def test_reference_is_periodic_mirrored_and_inside_actuator_limits():
    gait = Cat("cpu")
    p = torch.arange(2000, dtype=torch.float64) / 2000
    q = gait.reference(p)
    assert torch.isfinite(q).all()
    assert (q - q.roll(1, 0)).abs().max() < 0.02
    mirrored = q.view(-1, 4, 3)[:, [1, 0, 3, 2]] * q.new_tensor([-1, 1, 1])
    torch.testing.assert_close(q.roll(1000, 0), mirrored.flatten(1), atol=1e-12, rtol=0)
    model, _ = create_model([])
    low, high = torch.tensor(model.actuator_ctrlrange.T)
    assert ((low < q) & (q < high)).all()


def test_touchdown_origins_include_lateral_shift_and_teacher_uses_same_ik():
    task = Task(gait="cat", toys=0)
    gait = task.gait
    assert (gait.hz, gait.duty, gait.speed, gait.lift) == (0.80, 0.8075, 0.20, 0.125)
    phases = gait.touchdown_phases()
    leg = torch.arange(4)
    assert (~gait.clock(phases - 1e-4)[0][leg, leg]).all()
    assert gait.clock(phases + 1e-4)[0][leg, leg].all()
    q = task.home.repeat(4, 1)
    q[:, robot.ACTUATED_INDICES] = gait.reference(phases)
    p, R = torch.zeros(4, 3), torch.eye(3).repeat(4, 1, 1)
    feet = robot.feet(p, R, q)
    torch.testing.assert_close(feet[leg, leg, :2], task.nominal)
    # Check each leg reaches its own locked world goal at touchdown.
    p[:, 2] = .38
    before = phases - (1. - gait.duty)
    state = (p, R, p*0, p*0, q, q*0)
    guide = Guidance(task, 4)
    guide.act(state, before, clearance=False)
    goal = guide.target_xy[leg, leg].clone()
    p[:, 0] += .02
    action = guide.act(state, phases - gait.hz * .02, clearance=False)
    assert not guide.blocked[leg, leg].any()
    q[:, robot.ACTUATED_INDICES] = task.targets(phases, action)
    actual = robot.feet(p, R, q)[leg, leg]
    torch.testing.assert_close(actual[:, :2], goal, atol=1e-5, rtol=0)
    assert actual[:, 2].abs().max() < 1e-5


def test_soft_landing_tracks_each_leg_and_legacy_trot_is_still_default():
    cat = Cat("cpu")
    phase = cat.touchdown_phases() + 0.03 * cat.hz
    expected, landing = cat.contact_clock(phase)
    torch.testing.assert_close(landing.diagonal(), torch.ones(4))
    torch.testing.assert_close(expected.diagonal(), torch.full((4,), 0.5))
    old = Task(toys=0).gait
    assert type(old) is Trot
    assert (old.hz, old.duty, old.speed, old.lift) == (1.65, 0.60, 0.20, 0.079)
