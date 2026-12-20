"""The four-beat clock shapes the Cat reward without prescribing joint commands."""

import torch

from qyro_t1.lab_tasks import gait_settings
from t1 import robot, world_reference
from t1.gait import SmoothCat, Trot
from t1.sim import DT
from t1.task import Task


TASK = gait_settings(SmoothCat.name)


def test_lab_cat_clock_matches_the_four_beat_task():
    assert TASK["gait"] == "cat-smooth" and TASK["precision"]
    assert tuple(TASK[k] for k in ("frequency", "duty", "speed", "lift")) == (.86, .793, .20, .085)
    gait = Task(toys=0, **TASK).gait
    assert isinstance(gait, SmoothCat)
    assert (gait.hz, gait.duty, gait.speed, gait.lift) == (.86, .793, .20, .085)
    # Sample bin centres so switch boundaries never land on a sample.
    phase = (torch.arange(4000) + .5) / 4000
    stance, wave, _ = gait.clock(phase)
    assert (stance.sum(-1) >= 3).all()
    assert stance.sum(0).tolist() == [3172] * 4
    assert stance.all(-1).sum() == 688
    assert torch.equal(stance.roll(2000, 0), stance[:, [1, 0, 3, 2]])
    assert wave[stance].abs().max() < 1e-6
    lifting = stance.roll(1, 0) & ~stance
    assert lifting.nonzero()[:, 1].tolist() == [2, 0, 3, 1]  # RL, FL, RR, FR
    assert gait.clock(torch.tensor([0., .5]))[0].all()


def test_cat_geometric_scoring_centres_match_the_diagnostic_gait_at_touchdown():
    task = Task(toys=0, **TASK)
    phase = task.gait.touchdown_phases()
    # FK of the independent baseline is an oracle for the static XY calculation only.
    q = task.home.repeat(4, 1)
    q[:, robot.ACTUATED_INDICES] = task.gait.reference(phase)
    feet = robot.feet(torch.zeros(4, 3), torch.eye(3).expand(4, 3, 3), q)
    leg = torch.arange(4)
    torch.testing.assert_close(task.nominal, feet[leg, leg, :2], atol=1e-6, rtol=0.)
    # The scoring clock allows a 30 ms contact delay on every leg.
    _, landing = task.gait.contact_clock(phase + .03 * task.gait.hz)
    torch.testing.assert_close(landing.diagonal(), torch.ones(4))


def test_cat_reward_prefers_the_correct_leg_without_any_reference_action(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("A Cat clock must not synthesize a joint reference")

    for cls in (Trot, SmoothCat):
        monkeypatch.setattr(cls, "reference", forbidden)
        monkeypatch.setattr(cls, "joint_targets", forbidden)
    monkeypatch.setattr(world_reference, "prepare", forbidden)
    monkeypatch.setattr(world_reference, "compose", forbidden)

    task = Task(**dict(TASK, seed=2000, toys=16))
    # Evaluate each leg at mid-swing. A real or imagined step scores the next clock tick.
    apex = torch.tensor([.125, .375, .625, .875])
    phase = apex - task.gait.hz * DT
    torch.testing.assert_close(task.advance(phase), apex)
    p = torch.tensor([[0., 0., .38]]).expand(4, -1)
    v = torch.tensor([[.20, 0., 0.]]).expand(4, -1)
    q = task.home.expand(4, -1)
    state = p, torch.eye(3).expand(4, -1, -1), v, v * 0., q, q * 0.
    successor = (p + v * DT, *state[1:])
    action = torch.zeros(4, 12)
    torch.testing.assert_close(task.targets(apex, action), task.action_home.expand_as(action))
    contact = torch.ones(4, 4)
    matching = contact - torch.eye(4)[[2, 0, 3, 1]]

    def score(next_contact):
        reward, done, _, info = task.reward(
            state, successor, action, action, phase, contact, next_contact, sweep=True,
        )
        assert torch.isfinite(reward).all() and not done.any()
        return info["clock_reward"]

    assert (score(matching) > score(matching.roll(1, 0))).all()
