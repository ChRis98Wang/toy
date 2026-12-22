"""Opt-in Lab C-DR time budget shaping, independent of course promotion."""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from qyro_t1.curriculum import ContactCurriculum
from tools import waypoint_trial


def test_deadline_weight_defaults_and_resume():
    args = SimpleNamespace(lab_task=waypoint_trial.LAB_C_TASK, extend_from=None,
                           event_weight=3.75, risk_feedback="on")
    waypoint_trial.configure(args, None)
    assert args.deadline_weight == 0.
    ck = dict(record=dict(deadline_weight=3., event_weight=3.75, risk_feedback="on"))
    args.deadline_weight = None
    waypoint_trial.configure(args, ck)
    assert args.deadline_weight == 3.
    for weight in (1., -1., float("nan"), float("inf")):
        args.deadline_weight = weight
        with pytest.raises(ValueError, match="deadline-weight"):
            waypoint_trial.configure(args, ck)
    args.lab_task, args.deadline_weight = "cat-waypoint-risk", 3.
    with pytest.raises(ValueError, match="cat-waypoint-c-dr"):
        waypoint_trial.configure(args, None)


requires_model = pytest.mark.skipif(not (Path(__file__).parents[1] / "assets/t1.xml").is_file(),
                                    reason="requires locally supplied T1 MJCF")


@requires_model
def test_deadline_delta_is_bounded_and_cannot_reward_quitting_or_rocking():
    from t1.task import deadline_delta, DT
    x = torch.tensor([0., 2.8, 2.8, 2.8, 3.115, 2.8])
    y = torch.tensor([.002, 2.8, 2.805, 2.805, 3.121, 2.81], requires_grad=True)
    seconds = torch.tensor([18., 1., 1., 1., DT, DT])
    failed = torch.tensor([False, False, False, True, False, False])
    change, lag = deadline_delta(x, y, seconds, failed)
    assert change.abs().max() <= 1
    assert lag[0] == change[0] == 0
    assert change[3] < change[1] < 0 < change[2]
    assert change[4] > 0 and lag[4] == 0
    assert lag[5].item() == pytest.approx(.31)
    grad, = torch.autograd.grad(change.sum(), y)
    assert torch.isfinite(grad).all() and grad[2] > 0 and grad[3] == 0
    returning, _ = deadline_delta(y, x, seconds - DT, failed)
    assert change[2] + returning[2] < 0


@requires_model
def test_deadline_real_and_imagined_share_clock_and_only_live_steps(monkeypatch):
    from t1.task import Task, deadline_delta, DT
    from t1.learner import Learner
    from t1.waypoints import FanSampler

    task = Task(toys=0, gait="cat-smooth", waypoint_mode="fan")
    agent = Learner(task, "cpu", hidden=32)
    agent.horizon = 3
    p = torch.tensor([[[2.8, 0., .38], [2.8, 0., .38]]])
    q = task.home.expand(1, 2, -1)
    state = p, torch.eye(3).expand(1, 2, 3, 3), p * 0, p * 0, q, q * 0
    batch = dict(s=state, prev_action=torch.zeros(1, 2, 12), phase=torch.zeros(1, 2),
                 contact=torch.ones(1, 2, 4), done=torch.zeros(1, 2, dtype=torch.bool),
                 route=FanSampler(2141, False, "cpu").initial(state), remaining=torch.tensor([[DT, 1.]]))
    starts = torch.arange(2)
    with torch.no_grad():
        original = agent._imagine(batch, starts)
    assert "imagined_deadline_reward" not in original[-1]
    task.deadline_weight = 3.
    recorded = []
    score = task.reward

    def check(*args, **kwargs):
        result = score(*args, **kwargs)
        info = result[-1]
        recorded.append(info["route_deadline_reward"])
        expected, lag = deadline_delta(args[0][0][:, 0], args[1][0][:, 0],
                                       kwargs["remaining"], info["fall"] | info["outside"])
        torch.testing.assert_close(info["route_deadline_reward"], 3. * expected)
        torch.testing.assert_close(info["route_deadline_lag_m"], lag)
        return result

    monkeypatch.setattr(task, "reward", check)
    with torch.no_grad():
        shaped = agent._imagine(batch, starts)
    torch.testing.assert_close(original[3], shaped[3])
    assert shaped[3][:, 0].tolist() == [True, False, False]
    extra = torch.stack(recorded)[shaped[3]].mean()
    torch.testing.assert_close(shaped[-1]["imagined_deadline_reward"], extra)
    torch.testing.assert_close(shaped[-1]["imagined_reward"], original[-1]["imagined_reward"] + extra)


@requires_model
def test_lab_to_lab_transfer_keeps_timed_wm_and_starts_clean_window():
    from t1.gait import gait_settings
    from t1.learner import Learner
    from t1.task import Task
    from t1.warmup import Warmup
    from tools.strict_timed import init_from, validate_warm_start
    settings = gait_settings("cat-smooth")
    task = Task(toys=0, dr_profile="deploy", waypoint_mode="fan", **settings)
    previous = Learner(task, "cpu", hidden=1024, physics_mode="timed")
    previous._add_contact_risk().positives.fill_(64)
    old = ContactCurriculum(mode="progressive", level=5, layout=141, completed=3212, streak=1)
    ck = dict(backend="isaaclab", lab_task=waypoint_trial.LAB_C_TASK, hidden=1024, wheel_kd=.5,
              continue_on_contact=True, waypoint_mode="fan", toy_limit_n=.5, task=settings,
              learner=previous.state_dict(), contact_curriculum=asdict(old),
              record=dict(seed=2141, reward_profile="stable-progress", contact_cost_scale=1.,
                          gait_cost_scale=1., event_weight=3.75, risk_feedback="on", actor_lr=1e-5))
    course = waypoint_trial.lab_c_course(ck)
    assert course.current() == ("continue-64", 64, 2142)
    assert course.completed == course.streak == 0
    validate_warm_start(ck, "timed", Warmup())
    new = Learner(task, "cpu", hidden=1024, physics_mode="timed")
    assert init_from(new, SimpleNamespace(kd=.5, settings=settings), ck, transfer_c=True)
    for key in ("policy", "critic", "contact_risk", "fpm", "wm"):
        torch.testing.assert_close(new.models[key].state_dict(), previous.models[key].state_dict(), atol=0., rtol=0.)
    assert not any(opt.state for opt in new.optimizers.values())
    with pytest.raises(ValueError, match="mature"):
        waypoint_trial.lab_c_course(dict(ck, lab_task="cat-waypoint-risk"))
