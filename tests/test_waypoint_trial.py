from argparse import Namespace
from dataclasses import asdict

import pytest

from qyro_t1.curriculum import ContactCurriculum
from tools import waypoint_trial as trial


def test_transfer_at_32_restarts_only_layout_and_votes(monkeypatch):
    monkeypatch.setattr(trial, "parent_source", lambda: "verified")
    models = dict.fromkeys(("policy", "critic", "wm", "fpm", "contact_risk"))
    course = ContactCurriculum(mode="progressive", level=3, layout=7, streak=1, completed=420, goals=320)
    ck = dict(runner=trial.RUNNER, source="verified", task=dict(gait="cat-smooth"), continue_on_contact=True,
              learner=dict(models, optimizers=models.copy(), fpm_active=True, action_contract="world_ik_v1"),
              warmup=dict(wm_only_iters=300, fpm_bootstrap=1500), iteration=20000,
              contact_curriculum=asdict(course), record=dict(contact_cost_scale=1., seed=2007, actor_lr=1e-5,
                                                           run_s=86400, rollout=40, num_envs=2048))
    new, segment = trial.transfer(ck)
    assert new.current() == ("continue-32", 32, 2008)
    assert new.completed == new.streak == new.started_s == 0 and new.gate == course.gate
    assert segment["iteration"] == 20000 and segment["actor_lr"] == 1e-5
    args = Namespace(extend_from="parent", risk_feedback=None, event_weight=None, continue_on_contact=True,
                     num_envs=2048, rollout=40)
    trial.configure(args, ck)
    assert args.event_weight == 3.75 and args.risk_feedback == "on"
    args.event_weight = 2.5
    with pytest.raises(ValueError, match="event weight"):
        trial.configure(args, ck)
    with pytest.raises(ValueError, match="original"):
        trial.transfer(dict(ck, source="unrelated"))
    ck["contact_curriculum"]["level"] = 1
    with pytest.raises(ValueError, match="32 toys"):
        trial.transfer(ck)
    ck["learner"]["optimizers"].pop("contact_risk")
    with pytest.raises(ValueError, match="optimizers"):
        trial.transfer(ck)


@pytest.mark.parametrize("layout", [264, 265])
def test_c_course_preserves_saved_level_and_advances_once(layout):
    old = ContactCurriculum(mode="progressive", level=5, layout=layout, started_s=500.,
                            completed=4105, goals=2811, streak=1, impact_streak=1)
    ck = dict(continue_on_contact=True, waypoint_mode="fan", toy_limit_n=.5,
              learner=dict(contact_risk={}, critic={}, fpm_active=True),
              contact_curriculum=asdict(old),
              record=dict(seed=2264, reward_profile="stable-progress", contact_cost_scale=1.,
                          gait_cost_scale=1., event_weight=3.75, risk_feedback="on", actor_lr=1e-5))
    course = trial.lab_c_course(ck)
    assert course.current() == ("continue-64", 64, 2265)
    assert course == ContactCurriculum(mode="progressive", level=5, layout=265)
    for key, wrong in (("event_weight", 2.5), ("risk_feedback", "shadow"), ("gait_cost_scale", .2)):
        with pytest.raises(ValueError, match="mature"):
            trial.lab_c_course(dict(ck, record=dict(ck["record"], **{key: wrong})))
    with pytest.raises(ValueError, match="mature"):
        trial.lab_c_course(dict(ck, backend="isaaclab"))
