"""Regression checks for the shared first-traversal teacher scorer."""
from types import SimpleNamespace
import sys

import pytest
import torch

from tools.eval_teacher import per_foot_metrics, summarize
from tools.teacher_rollout import _check_protocol, _collect, _domain_mix, _settings, _sustained_peak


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


class _Landings(_Scene):
    def step(self, action):
        super().step(action)
        # Lane 0 finishes after a single exact landing, lane 2 never lands
        # in the field. Invalid/unsafe/hit landings stay in the denominator.
        td = torch.tensor([[1, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]], dtype=torch.bool)
        self.info.update(
            touchdown=td, target_valid=torch.tensor([[1, 1, 1, 0]], dtype=torch.bool),
            unsafe=torch.tensor([[0, 0, 1, 0]], dtype=torch.bool),
            landing_overlap=torch.tensor([[0, 0, 1, 0]], dtype=torch.bool),
            foot_toy=torch.tensor([[0, 1, 0, 0]], dtype=torch.bool),
            error=torch.tensor([[.01, .01, .01, .25], [.05, .01, .01, .25], [.01, .01, .01, .25]]),
            stance_slip_mps=torch.tensor([.2, .1, .3]),
        )
        x = torch.tensor([[.30, 0., 1., 2.90], [2.90, .35, .45, .6], [.1, .15, .16, .2]])
        if self.continuing:
            self.info["foot_x"] = x
        else:
            self.task = SimpleNamespace(feet=lambda state: x[..., None])


@pytest.mark.parametrize("fmn", [False, True])
def test_pre_reset_landing_denominators_and_weighted_aggregation(monkeypatch, fmn):
    monkeypatch.setitem(sys.modules, "t1.sim", SimpleNamespace(DT=.02, SUBSTEPS=5))
    monkeypatch.setitem(sys.modules, "t1.course", SimpleNamespace(START=.30, FINISH=2.90))
    a, b, c = _collect(_Landings(fmn), lambda: None, SimpleNamespace(continue_on_contact=fmn), 3)
    assert a["field_landings"] == a["field_precise_1cm"] == a["stance_slip_steps"] == 1
    assert b["field_landings"] == 12 and b["field_valid_landings"] == 9
    assert b["field_precise_rate"] == b["field_landing_overlap_rate"] == b["field_toy_rate"] == .25
    assert b["field_precise_1cm_rate"] == 0 and b["field_target_error_cm"] == pytest.approx(7/3)
    assert c["field_landings"] == 0 and c["field_precise_rate"] is None
    total = summarize([a, b, c])
    assert total["field_precise_rate"] == pytest.approx(4/13)
    assert total["field_precise_1cm_rate"] == pytest.approx(1/13)
    assert total["field_target_error_cm"] == pytest.approx(22/10)
    assert total["stance_slip_mps"] == pytest.approx((.2 + 3 * .1 + 3 * .3) / 7)
    by_foot = per_foot_metrics([a, b, c])
    assert tuple(by_foot) == ("FL", "FR", "RL", "RR")
    assert sum(r["field_landings"] for r in by_foot.values()) == total["field_landings"]
    assert by_foot["FL"]["field_precise_1cm_rate"] == .25
    assert by_foot["FL"]["field_target_error_cm"] == pytest.approx(4.)
    assert by_foot["FR"]["field_toy_rate"] == 1.
    assert by_foot["RL"]["field_landing_overlap_rate"] == 1.
    # Touchdowns with invalid targets count against precision but carry no error label.
    assert by_foot["RR"]["field_valid_landings"] == 0
    assert by_foot["RR"]["field_precise_rate"] == 0.
    assert by_foot["RR"]["field_target_error_cm"] is None
    assert a["per_foot"]["FR"]["field_landings"] == 0
    assert a["per_foot"]["FR"]["field_precise_rate"] is None
    assert a["per_foot"]["FR"]["field_toy_rate"] is None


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
    assert a["remaining_m"] == 0. and a["net_forward_mps"] == pytest.approx(3.13 / .02)
    assert not b["dr_full"] and b["goal"] and b["gentle_goal"] and not b["clean_goal"]
    assert c["reason"] == "timeout" and c["toy_events"] == 3 and not c["goal"]
    assert c["remaining_m"] == pytest.approx(3.12 - 2.4)
    assert c["net_forward_mps"] == pytest.approx(2.4 / .06)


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
    assert (opts.teacher_speed, opts.episode_seconds, opts.finish_lead_m, opts.fan_fov_deg) == (.2, 18, .15, 112)
    assert opts.toy_shapes == "classic"
    assert opts.contact_cone == "pyramidal"
    assert not opts.adaptive_speed
    ck["task"]["speed"] = .5
    ck["record"] = {"toy_shapes": "rich"}
    opts = _settings(ck, 10, "cpu", "auto", False, None, "fmn", None,
                     episode_seconds=22, finish_lead_m=0., fan_fov_deg=60)
    assert (opts.teacher_speed, opts.episode_seconds, opts.finish_lead_m, opts.fan_fov_deg) == (.5, 22, 0., 60)
    assert opts.toy_shapes == "rich"
    override = _settings(ck, 10, "cpu", "auto", False, None, None, None, toy_shapes="classic")
    assert override.toy_shapes == "classic"
    with pytest.raises(ValueError, match="Isaac Lab"):
        _settings(ck, 10, "cpu", "mjlab", False, None, None, None)
    with pytest.raises(ValueError, match="Unsupported toy shapes"):
        _settings(ck, 10, "cpu", "auto", False, None, None, None, toy_shapes="invalid")
    with pytest.raises(ValueError, match="deploy"):
        _settings(ck, 10, "cpu", "auto", False, "off", None, .5)
    with pytest.raises(ValueError, match="FMN"):
        _settings(ck, 10, "cpu", "mjlab", False, None, "fmn", None)


def test_contact_cone_uses_saved_setting_or_lab_override_only():
    ck = dict(format="qyro_t1_tgi_v1", task=dict(toys=64), backend="isaaclab",
              record=dict(contact_cone="elliptic"))
    def settings(backend="auto", cone=None):
        return _settings(ck, 10, "cpu", backend, False, None, None, None, contact_cone=cone)
    assert settings().contact_cone == "elliptic"
    assert settings("lab", "pyramidal").contact_cone == "pyramidal"
    with pytest.raises(ValueError, match="Isaac Lab"):
        settings("mjlab")
    ck["backend"] = "mjlab"
    ck["record"] = {}
    with pytest.raises(ValueError, match="Isaac Lab"):
        settings(cone="elliptic")
    assert settings().contact_cone == "pyramidal"
    ck["record"] = {"contact_cone": "unknown"}
    with pytest.raises(ValueError, match="contact cone"):
        settings("lab")


@pytest.mark.parametrize("speed", [.6, .8, 1.])
def test_trot_precision_uses_saved_speed(speed):
    from t1.domain import checkpoint_config
    ck = dict(format="qyro_t1_tgi_v1", task=dict(toys=80, gait="trot-precision", speed=speed),
              record=dict(adaptive_speed=True),
              domain=checkpoint_config("deploy"), waypoint_mode="fan", backend="isaaclab")
    opts = _settings(ck, 10, "cpu", "auto", True, None, None, None)
    assert (opts.gait, opts.teacher_speed) == ("trot-precision", speed)
    assert opts.adaptive_speed and opts.lab_task == "trot-waypoint-c-dr"
    del ck["task"]["speed"]
    with pytest.raises(ValueError, match="trained speed"):
        _settings(ck, 10, "cpu", "auto", True, None, None, None)


def test_protocol_guard_detects_stale_fmn_scene():
    env = _Scene(True)
    env.task = SimpleNamespace(finish_lead_m=.15, fan_fov_deg=112, gait=SimpleNamespace(speed=.5))
    args = SimpleNamespace(episode_seconds=22, finish_lead_m=.15, fan_fov_deg=112, teacher_speed=.5,
                           toy_shapes="classic", adaptive_speed=False)
    with pytest.raises(ValueError, match="episode_seconds"):
        _check_protocol(env, args)
    env.max_episode_length = 1100
    _check_protocol(env, args)
    args.contact_cone = "elliptic"
    with pytest.raises(ValueError, match="contact cone"):
        _check_protocol(env, args)
    env.contact_cone = "pyramidal"
    with pytest.raises(ValueError, match="contact cone"):
        _check_protocol(env, args)
    env.contact_cone = "elliptic"
    _check_protocol(env, args)
    args.toy_shapes = "rich"
    with pytest.raises(ValueError, match="toy shapes"):
        _check_protocol(env, args)
    env.task.toy_shapes = "rich"
    _check_protocol(env, args)
    args.adaptive_speed = True
    with pytest.raises(ValueError, match="adaptive speed"):
        _check_protocol(env, args)
    env.task.adaptive_speed = True
    _check_protocol(env, args)
    args.finish_lead_m = 0.
    with pytest.raises(ValueError, match="waypoint"):
        _check_protocol(env, args)


def test_lab_cone_must_match_solver_readback():
    mj = pytest.importorskip("mujoco")
    env = _Scene(True)
    env.max_episode_length = 900
    env.contact_cone = "elliptic"
    env.task = SimpleNamespace(finish_lead_m=.15, fan_fov_deg=112)
    env.sim = SimpleNamespace(mj_model=mj.MjModel.from_xml_string('<mujoco><option cone="elliptic"/></mujoco>'),
                              wp_model=SimpleNamespace(opt=SimpleNamespace(cone=mj.mjtCone.mjCONE_PYRAMIDAL)))
    args = SimpleNamespace(backend="isaaclab", contact_cone="elliptic", episode_seconds=18,
                           finish_lead_m=.15, fan_fov_deg=112, teacher_speed=None,
                           toy_shapes="classic", adaptive_speed=False)
    with pytest.raises(ValueError, match="Warp"):
        _check_protocol(env, args)
    env.sim.wp_model.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    _check_protocol(env, args)


def test_measured_top_speed_needs_half_a_second():
    assert _sustained_peak(torch.ones(24), .02) is None
    increments = torch.zeros(50)
    increments[17:42] = .02
    assert _sustained_peak(increments, .02) == pytest.approx(1.)
    # A single frame at 5 m/s corresponds to only 0.2 m/s over 500 ms.
    increments.zero_()
    increments[0] = .1
    assert _sustained_peak(increments, .02) == pytest.approx(.2)
