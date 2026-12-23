"""Play must use the saved clock, distinguish the finish and render the pre-reset state."""
from contextlib import nullcontext
from pathlib import Path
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
    assert opts.fpm and not options("--no-fpm").fpm
    assert (args.backend, args.teacher_speed, args.dr_profile) == ("isaaclab", .50, "deploy")
    assert args.contact_cone == "elliptic"
    saved_cone = options("--contact-cone", "checkpoint")
    assert play.configuration(saved_cone, checkpoint())[0].contact_cone == "pyramidal"
    assert play.configuration(saved_cone, checkpoint(contact_cone="elliptic"))[0].contact_cone == "elliptic"
    override = options("--contact-cone", "pyramidal")
    assert play.configuration(override, checkpoint(contact_cone="elliptic"))[0].contact_cone == "pyramidal"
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
    assert "max_floor_penetration_mm" not in row


@pytest.mark.parametrize("headless", [True, False])
def test_signed_clearance_and_peak_use_pre_reset_poses(monkeypatch, headless):
    mj = pytest.importorskip("mujoco")
    model = mj.MjModel.from_xml_string("""<mujoco><option cone="elliptic"/><worldbody>
      <geom name="floor" type="plane" size="1 1 .1"/>
      <body><freejoint/>
        <geom name="foot_FL" type="sphere" size=".022" pos=".3 0 0"/>
        <geom name="foot_FR" type="sphere" size=".01" pos=".2 0 0"/>
        <geom name="foot_RL" type="cylinder" size=".07 .015" zaxis="0 1 0" pos=".1 0 .04"/>
        <geom name="foot_RR" type="cylinder" size=".07 .015" pos="-.1 0 .05"/>
      </body></worldbody></mujoco>""")
    texts = []
    if not headless:
        pytest.importorskip("PIL")
        pytest.importorskip("mujoco_warp")
        from tools import sim_play

        def open_window(m, data, callback):
            assert m is not model
            return nullcontext(SimpleNamespace(
                sync=lambda: None, is_running=lambda: True, lock=nullcontext,
                cam=mj.MjvCamera(), viewport=None, set_texts=lambda messages: texts.append(messages[0][2]),
                user_scn=mj.MjvScene(m, maxgeom=100)))

        monkeypatch.setattr(sim_play, "open_viewer", open_window)

    def state(z, rotation):
        return (torch.tensor([[0., 0., z]]), rotation[None], torch.zeros(1, 3), torch.zeros(1, 3),
                torch.empty(1, 0), torch.empty(1, 0))

    # On the final step roll by ninety degrees, swapping the two cylinder
    # supports. The live state after reset is deliberately unrelated.
    rolled = torch.tensor([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    frames = iter([(state(.018, torch.eye(3)), False), (state(.045, rolled), True)])
    plan = torch.zeros(1, 4, 3)
    task = SimpleNamespace(aim=lambda *args, **kw: plan, commanded_speed=lambda *_: .65, half_width=.9)
    legs = SimpleNamespace(task=task, phase=0., state=lambda: state(.4, torch.eye(3)), route=None,
                           _env=SimpleNamespace(step_dt=.02))

    def step(_):
        obs, done = next(frames)
        legs.transition = dict(next_s=obs, done=torch.tensor([done]))
        legs.info = dict(landing_plan=plan, timeout=torch.tensor([done]))

    env = SimpleNamespace(legs=legs, sim=SimpleNamespace(mj_model=model, replays=0), step_dt=.02, step=step,
                          reset=lambda: None, begin_rollout=lambda _: None, contact_cone="elliptic")
    opts = options("--headless") if headless else options("--once", "--no-paused")
    row = play.play(env, lambda: None, opts, 3, "test")
    assert row["reason"] == "timeout" and row["steps"] == 2
    assert row["contact_cone"] == "elliptic"
    assert row["max_floor_penetration_mm"] == pytest.approx(dict(FL=4., FR=0., RL=12., RR=25.), abs=1e-4)
    if not headless:
        assert "FL -4.0" in texts[0] and "FR +8.0" in texts[0]
        assert "RL +30.0" in texts[1] and "RR -25.0" in texts[1]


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


@pytest.mark.skipif(not (Path(__file__).parents[1] / "assets/t1.xml").is_file(), reason="needs T1 fixture")
@pytest.mark.parametrize("active,side", [(True, 9), (False, 9), (True, 5)])
@torch.no_grad()
def test_paused_foot_scans_match_the_action_and_do_not_resample(monkeypatch, active, side):
    mj = pytest.importorskip("mujoco")
    pytest.importorskip("PIL")
    pytest.importorskip("mujoco_warp")
    from t1 import robot
    from t1.gait import gait_settings
    from t1.learner import Learner
    from t1.task import Task
    from tools import sim_play

    task = Task(seed=88, toys=64, **gait_settings("trot-precision", teacher_speed=1.))
    agent = Learner(task, "cpu", 8)
    if side == 5:
        agent._build(8, 3e-4, legacy=False, coarse_scan=True)
    agent.fpm_active = active
    agent.fpm.net[-1].bias[:] = torch.tensor([.02, -.03] * 4)
    # Rotate the actor frame and offset its observed position from the physical
    # display pose. The scan must use the former even if Lab resets the latter.
    yaw = torch.tensor([[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]])
    state = (torch.tensor([[1., 0., .38]]), yaw, torch.zeros(1, 3), torch.zeros(1, 3),
             task.home[None], torch.zeros(1, 14))
    sensed = (state[0] + torch.tensor([[.05, .03, .01]]), *state[1:])
    phase, prev = torch.zeros(1), torch.zeros(1, 12)
    baseline = agent.act(sensed, prev, phase)
    net_inputs = []
    agent.policy.register_forward_pre_hook(lambda m, args: net_inputs.append(args[1]))
    legs = SimpleNamespace(agent=agent, task=task, phase=phase, state=lambda: state, route=None,
                           _env=SimpleNamespace(step_dt=.02))
    seen, images = [], []

    def open_window(model, data, callback):
        scene = mj.MjvScene(model, maxgeom=512)

        def sync():
            seen.append([g.pos.copy() for g in scene.geoms[:scene.ngeom]
                         if g.type == mj.mjtGeom.mjGEOM_SPHERE and np.isclose(g.size[0], .005)])
            if len(seen) <= 3:
                callback([ord("F"), ord("F"), 262][len(seen) - 1])

        return nullcontext(SimpleNamespace(
            sync=sync, is_running=lambda: len(seen) < 5, lock=nullcontext, user_scn=scene,
            cam=mj.MjvCamera(), viewport=mj.MjrRect(0, 0, 1280, 720), set_texts=lambda _: None,
            set_images=lambda pair: images.append(pair[1]), clear_images=lambda: images.append(None)))

    def step(action):
        torch.testing.assert_close(action, baseline)
        legs.transition = dict(next_s=state, done=torch.tensor([True]))
        legs.info = dict(landing_plan=torch.zeros(1, 4, 3), goal=torch.tensor([True]))

    monkeypatch.setattr(sim_play, "open_viewer", open_window)
    env = SimpleNamespace(legs=legs, sim=SimpleNamespace(mj_model=mj.MjModel.from_xml_string(robot.robot_xml()),
                                                        replays=0), step_dt=.02, step=step,
                          reset=lambda: None, begin_rollout=lambda _: None)
    play.play(env, lambda: agent.act(sensed, prev, phase), options("--once"), 1, "test")
    assert agent.task is task and len(net_inputs) == 1
    n = side ** 2
    assert list(map(len, seen)) == [4*n, 0, 4*n, 4*n]
    assert images[0].shape[2] == 3 and images[1] is None
    np.testing.assert_array_equal(seen[0], seen[-1])
    xyz = np.reshape(seen[0], (4, n, 3))
    expected = (task.feet(sensed)[0, :, :2] + torch.tensor([.03, .02]) if active else
                sensed[0][0, :2] + task.envelope.center @ yaw[0, :2, :2].T)
    xy = expected[:, None] + agent.scan_patch @ yaw[0, :2, :2].T
    np.testing.assert_allclose(xyz[:, :, :2], xy.numpy(), atol=1e-6)
    # Spheres sit 5 mm above each world sample. Actor values are relative to the base.
    observed = sensed[0][0, 2].item() - .4 - (xyz[:, :, 2] - .005)
    np.testing.assert_allclose(observed.ravel(), net_inputs[0][0, :4*n].numpy(), atol=1e-6)
