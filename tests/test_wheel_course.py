"""Trot wheel course schedules and transfer across contact-model versions."""

from types import SimpleNamespace

import pytest
import torch

from t1.gait_cost import TrainingSchedule
from t1.task import Task


@pytest.mark.parametrize("iteration,gait,target,approach,wheel,allow_demote", [
    (1, .2, .1, .2, .2, False),
    (1000, .2, .1, .2, .2, False),
    (1001, .2002, .10025, .20025, .20025, True),
    (2000, .4, .35, .45, .45, True),
    (3000, .6, .6, .7, .7, True),
    (4000, .8, .8, .85, .85, True),
    (5000, 1., 1., 1., 1., True),
    (6000, 1., 1., 1., 1., True),
])
def test_schedule_uses_restored_update_number(iteration, gait, target, approach, wheel, allow_demote):
    schedule = TrainingSchedule.for_update(iteration)
    assert (schedule.gait, schedule.target, schedule.approach, schedule.wheel) == pytest.approx(
        (gait, target, approach, wheel)
    )
    assert schedule.allow_demote is allow_demote


def test_early_costs_share_the_same_weight_in_simulation_and_imagination():
    task = Task(toys=16, seed=101)
    task.forward_start = True
    task.schedule = TrainingSchedule.for_update(1)
    p = torch.tensor([[.55, .04, .38]])
    q = task.home[None].clone()
    q[:, [0, 3, 6, 10]] = torch.tensor([.25, -.25, .25, -.25])
    q.requires_grad_()
    s = p, torch.eye(3)[None], p * 0, p * 0, q, q * 0
    a, c = torch.zeros(1, 12), torch.ones(1, 4)
    for sweep in (False, True):
        reward, _, _, info = task.reward(s, s, a, a, torch.tensor([.25]), c, c, sweep=sweep)
        for key, scale in (("landing_cost", .55 * .1), ("spread_cost", .2),
                           ("phase_cost", .2), ("approach_cost", .2)):
            grad, = torch.autograd.grad(reward.sum(), info[key], retain_graph=True)
            torch.testing.assert_close(grad, torch.full_like(grad, -scale))


def test_legacy_direct_trot_transfer_keeps_fresh_wheel_model():
    from t1.learner import Learner
    from tools.strict_timed import init_from

    task = Task("cpu", toys=0)
    source, target = Learner(task, "cpu"), Learner(task, "cpu")
    settings = dict(frequency=1.65, duty=.6, speed=.2, lift=.079, precision=True)
    legs = SimpleNamespace(kd=.5, settings=settings)
    state = source.state_dict()
    state.pop("wheel_wm_version")
    state.pop("gait")
    # Old averaged-force heads have incompatible dimensions and must not be copied.
    state["wm"] = {"net.0.weight": torch.zeros(1)}
    ck = dict(task=settings, learner=state, hidden=128, wheel_kd=.5)
    wm_before = target.wm.net[0].weight.detach().clone()
    critic_before = target.critic.net[0].weight.detach().clone()
    assert not init_from(target, legs, ck)
    for name in ("policy", "fpm"):
        torch.testing.assert_close(target.models[name].state_dict(), state[name])
    torch.testing.assert_close(target.wm.net[0].weight, wm_before)
    torch.testing.assert_close(target.critic.net[0].weight, critic_before)
    assert all(not opt.state for opt in target.optimizers.values())
    state["wheel_wm_version"] = -1
    with pytest.raises(ValueError, match="wheel WM version"):
        init_from(target, legs, ck)
