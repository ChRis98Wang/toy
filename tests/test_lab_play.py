"""Play must use the saved clock, distinguish the finish and render the pre-reset state."""
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools import lab_play as play


def checkpoint(**record):
    return dict(format="qyro_t1_tgi_v1", iteration=100, toy_limit_n=.5, waypoint_mode="fan",
                task=dict(seed=87, toys=80, gait="cat-smooth", speed=.5), record=record,
                continue_on_contact=True, domain=dict(profile="deploy", version=1))


def options(*args):
    return play.options(["--checkpoint", "unused.pt", "--device", "cpu", *args])


def test_options_and_scene():
    opts = options()
    args, seed, toys, steps = play.configuration(opts, checkpoint())
    assert opts.paused and not opts.headless
    assert (args.backend, args.teacher_speed, args.dr_profile) == ("isaaclab", .50, "deploy")
    assert not args.lab_graph and args.num_envs == 1
    assert (seed, toys, args.toy_shapes, args.finish_lead_m, args.fan_fov_deg, steps) == (87, 80, "classic", .15, 112, 900)
    saved = checkpoint(toy_shapes="rich", finish_lead_m=0., fan_fov_deg=60, episode_seconds=20)
    args, _, _, steps = play.configuration(opts, saved)
    assert (args.toy_shapes, args.finish_lead_m, args.fan_fov_deg, steps) == ("rich", 0., 60, 1000)
    opts = options("--headless", "--toys", "0", "--seed", "0", "--steps", "3", "--speed", ".5",
                   "--toy-shapes", "classic", "--finish-lead-m", ".15", "--fan-fov-deg", "112")
    args, seed, toys, steps = play.configuration(opts, saved)
    assert not opts.paused and (seed, toys, steps) == (0, 0, 3)
    assert (args.toy_shapes, args.finish_lead_m, args.fan_fov_deg) == ("classic", .15, 112)
    assert args.episode_seconds == 20 and args.teacher_speed == .5
    with pytest.raises(ValueError, match="steps"):
        play.configuration(options("--steps", "901"), checkpoint())
    with pytest.raises(SystemExit):
        options("--headless", "--paused")


def test_headless_keeps_last_tick_goal_even_after_lab_reset():
    def step(_):
        legs.transition = dict(next_s=(torch.tensor([[3.14, 0., .4]]),), done=torch.tensor([True]))
        legs.info = dict(timeout=torch.tensor([True]), goal=torch.tensor([True]),
                         episode_toy_events=torch.tensor([1]), episode_peak_toy_force_n=torch.tensor([17.]))
        legs.qpos = torch.zeros(1, 21)  # Lab already reset the lane

    legs = SimpleNamespace()
    env = SimpleNamespace(legs=legs, sim=SimpleNamespace(replays=5), step_dt=.02,
                          reset=lambda: None, step=step, begin_rollout=lambda _: None)
    row = play.play(env, lambda: None, options("--headless"), 1, "test")
    assert row["reason"] == "goal" and row["x_m"] == pytest.approx(3.14)
    assert row["steps"] == 1 and row["toy_events"] == 1 and row["lab_graph_replays"] == 5


def test_mirror_and_keys_without_glfw(monkeypatch):
    # Real MuJoCo mirror and overlay primitives. No solver ticks or GPU needed.
    mj = pytest.importorskip("mujoco")
    pytest.importorskip("PIL")
    pytest.importorskip("mujoco_warp")
    from tools import sim_play

    m = mj.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom size=".1"/></body>'
                                  '</worldbody></mujoco>')
    state = (torch.tensor([[1., .2, .36]]), torch.tensor([[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]]),
             torch.tensor([[.2, .3, 0.]]), torch.tensor([[.3, .7, .1]]), torch.empty(1, 0), torch.empty(1, 0))
    route = torch.tensor([[3.27, .1, .2]])
    plan = torch.ones(1, 4, 3)
    def aim(*args, pace):
        assert pace == .65
        return plan

    legs = SimpleNamespace(task=SimpleNamespace(aim=aim, commanded_speed=lambda *_: .65, half_width=.9),
                           phase=0., state=lambda: state, route=route, _env=SimpleNamespace(step_dt=.02))
    seen, ticks, resets = [], [], []
    def open_window(model, data, callback):
        assert model is not m
        def sync():
            seen.append(round(data.time, 3))
            np.testing.assert_allclose(data.qpos[3:7], [2**-.5, 0, 0, 2**-.5])
            np.testing.assert_allclose(data.qvel[3:6], [.7, -.3, .1])
            assert window.user_scn.ngeom > 4
            if len(seen) <= 3:
                callback([262, ord("R"), 32][len(seen)-1])  # single, reset paused, run
        window = SimpleNamespace(sync=sync, is_running=lambda: len(seen) < 6, lock=nullcontext,
                                 cam=mj.MjvCamera(), viewport=None, set_texts=lambda _: None,
                                 user_scn=mj.MjvScene(model, maxgeom=100))
        return nullcontext(window)

    monkeypatch.setattr(sim_play, "open_viewer", open_window)
    def step(_):
        ticks.append(1)
        legs.transition = dict(next_s=state, route=route, done=torch.tensor([False]))
        legs.info = dict(landing_plan=plan)

    env = SimpleNamespace(legs=legs, sim=SimpleNamespace(mj_model=m, replays=0), step_dt=.02,
                          reset=lambda: resets.append(1), step=step, begin_rollout=lambda _: None)
    row = play.play(env, lambda: None, options("--once"), 2, "test")
    assert row["reason"] == "truncated" and len(ticks) == 3 and len(resets) == 2
    assert seen == [0., .02, 0., .02, .04]
