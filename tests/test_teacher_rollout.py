"""Regression checks for the shared first-traversal teacher scorer."""
from types import SimpleNamespace
import sys

import pytest
import torch

from tools.teacher_rollout import _collect, _domain_mix, _settings


class _Scene:
    max_episode_length = 3

    def __init__(self, continuing):
        self.continuing = continuing
        self.action_manager = SimpleNamespace(get_term=lambda _: self)
        self.phase = torch.tensor([0., .5, .5])
        self.route = None
        self.qpos = torch.zeros(3, 1)
        self.dynamics = SimpleNamespace(
            intensity=torch.tensor([1., .25, 1.]), floor=0,
            sim=SimpleNamespace(model=SimpleNamespace(geom_friction=torch.ones(3, 1, 3))))
        self.feedback = SimpleNamespace(cmd_ticks=torch.tensor([2, 3, 0]), obs_ticks=torch.tensor([1, 0, 0]))
        self.tick = 0

    def step(self, action):
        self.tick += 1
        t = self.tick
        self.phase.fill_(.75)
        self.dynamics.intensity.zero_()
        self.feedback.cmd_ticks.zero_()
        # Lane 0 restarts immediately with completely different metrics.
        done = torch.tensor([True, t == 3, t == 3])
        dx = torch.tensor([3.13 if t == 1 else 0., 1.5 * t, .8 * t])
        self.transition = dict(done=done, next_s=(dx[:, None],))
        self.info = dict(goal=torch.tensor([t == 1, t == 3, False]),
                         fall=torch.tensor([t > 1, False, False]),
                         timeout=torch.tensor([False, t == 3, t == 3]),
                         outside=torch.zeros_like(done), target_blocked=torch.zeros_like(done))
        if self.continuing:
            self.info.update(episode_dx_m=dx, episode_toy_events=torch.tensor([0, 2, 3]),
                             episode_peak_toy_force_n=torch.tensor([0. if t == 1 else 200., 60., 72.]))
        else:
            self.info.update(toy_termination=torch.tensor([t == 1, False, False]),
                             first_toy_substep=torch.tensor([3, 0, 0]),
                             peak_toy_force_n=torch.tensor([30., .4 / t, .3]))


@pytest.fixture()
def collect(monkeypatch):
    # The scoring math does not require the private MJCF.
    monkeypatch.setitem(sys.modules, "t1.sim", SimpleNamespace(DT=.02, SUBSTEPS=5))
    monkeypatch.setitem(sys.modules, "t1.course", SimpleNamespace(FINISH=2.90))

    def run(continuing=True, steps=3):
        opts = SimpleNamespace(continue_on_contact=continuing)
        return _collect(_Scene(continuing), lambda: None, opts, steps)

    return run


def test_only_first_episode_counts_and_dr_is_pre_reset(collect):
    a, b, c = collect()
    assert (a["steps"], a["reason"], a["clean_goal"]) == (1, "goal", True)
    assert a["phase"] == 0 and a["dr_full"] and a["cmd_delay_ms"] == 8
    assert a["feedback_delay_ms"] == 20 and a["dx_m"] == pytest.approx(3.13)
    assert a["first_time_s"] is None and a["peak_force_n"] == 0
    assert not b["dr_full"] and b["goal"] and b["gentle_goal"] and not b["clean_goal"]
    assert c["reason"] == "timeout" and c["toy_events"] == 3 and not c["goal"]


def test_strict_contacts_override_simultaneous_goal(collect):
    a, b, c = collect(False)
    assert a["reason"] == "collision" and not a["goal"] and a["toy_events"] == 1
    assert a["first_time_s"] == pytest.approx(.012)
    assert b["goal"] and b["clean_goal"] and b["peak_force_n"] == pytest.approx(.4)
    assert c["reason"] == "timeout"


def test_short_smoke_not_a_timeout(collect):
    a, b, c = collect(steps=2)
    assert a["goal"] and b["reason"] == c["reason"] == "truncated"


def test_dr_sampler_restored_on_exception(monkeypatch):
    import t1
    stub = SimpleNamespace(WEAK_SHARE=.25)
    monkeypatch.setattr(t1, "dynamics", stub, raising=False)
    with pytest.raises(RuntimeError):
        with _domain_mix(.2):
            assert stub.WEAK_SHARE == .8
            raise RuntimeError
    assert stub.WEAK_SHARE == .25


def test_checkpoint_protocol():
    from t1.domain import checkpoint_config
    ck = dict(format="qyro_t1_tgi_v1", task=dict(toys=80, gait="cat-smooth"),
              domain=checkpoint_config("deploy"), waypoint_mode="fan", backend="isaaclab",
              continue_on_contact=True, toy_limit_n=.5)
    opts = _settings(ck, 10, "cpu", "auto", True, None, None, .5)
    assert (opts.backend, opts.dr_profile, opts.lab_graph) == ("isaaclab", "deploy", False)
    assert opts.continue_on_contact and opts.full_share == .5
    with pytest.raises(ValueError, match="deploy"):
        _settings(ck, 10, "cpu", "auto", False, "off", None, .5)
    with pytest.raises(ValueError, match="FMN"):
        _settings(ck, 10, "cpu", "mjlab", False, None, "fmn", None)
