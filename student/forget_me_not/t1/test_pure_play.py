"""Exercise pure Play without a display, renderer or Lab."""
from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from . import distill_play as play
from .distill_policy import JointStudent
from .distill_rollout import Stream

CLI = ["--toy-root", ".", "--checkpoint", "student.pt", "--device", "cpu"]


@pytest.mark.parametrize("flags", [
    ["--teacher", "teacher.pt"], ["--demo-fraction", "0.1"], ["--full-dr", "--vision-dr", "off"],
])
def test_play_rejects_conflicting_options(flags):
    with pytest.raises(SystemExit):
        play.options(CLI + flags)


def test_custom_toys_do_not_weaken_checkpoint_dr():
    active = dict(layout=1, layout_steps=0, toys=80, full=.75, heavy=.70, beta=.5, phase="early", progress=.5)
    cfg = dict(seed=10, adaptive_distill="adaptive_v2", mixed_schedule={}, progressive_dr=True)
    args = play.configuration(play.options(CLI + ["--toys", "4"]), dict(config=cfg, mix_g=dict(last=active)))
    assert (args.full_share, args.heavy_probability) == (.75, .70)


@pytest.fixture
def trial(monkeypatch):
    # Real Stream, model decoding and one-shot actuator audit. Only replace
    # the simulation, simulated sensors and the actor's neural computation.
    model = JointStudent().eval()
    actions = []
    mean = torch.full((1, 12), .11)

    def act(*args, **kw):
        actions.append(mean)
        return mean, args[4], dict(choice=None)

    model.act = act
    dynamics = SimpleNamespace(intensity=torch.ones(1), floor=0, sim=SimpleNamespace(
        model=SimpleNamespace(geom_friction=torch.ones(1, 1, 1))))
    legs = SimpleNamespace(student_only=True, labels=False, pending_plan=None, label_graph=None,
                           task=SimpleNamespace(toys=[]),
                           policy_state=lambda: None, state=lambda: (None, None, None), did_reset=False,
                           dynamics=dynamics, feedback=SimpleNamespace(cmd_ticks=torch.tensor([1]),
                                                                      obs_ticks=torch.tensor([0])))
    env = SimpleNamespace(device="cpu", num_envs=1, step_dt=.02, legs=legs, begin_rollout=lambda i: None,
                          sim=SimpleNamespace(mj_model=None), reset=lambda: None, goal=False)
    visual = SimpleNamespace(enhanced=True, steps=torch.ones(1), params={"strength": torch.ones(1)},
                             episodes=SimpleNamespace(params=dict(strength=np.ones(1), heavy=np.ones(1),
                                                                  latency=np.array([3]))))
    camera = SimpleNamespace(enable_preview=lambda: None, visual=visual, fresh_ids=[0],
                             capture=lambda *args, **kw: (None, None))
    monkeypatch.setitem(sys.modules, __package__ + ".distill_camera",
                        SimpleNamespace(ToyCamera=lambda *args, **kw: camera))
    monkeypatch.setattr(Stream, "_sensors", lambda *args: dict(proprio=None, command=None))

    def step(target):
        assert torch.equal(target, model.decode(mean))
        legs.student_commands.consume(target)
        legs.target = target
        legs.transition = dict(done=torch.tensor([env.goal]))
        legs.info = dict(episode_toy_events=[2], episode_peak_toy_force_n=[60.],
                         numeric_reset=[False], goal=[env.goal])

    env.step = step

    def run(*flags):
        from .distill import _apply_spatial_options

        a = play.configuration(play.options(CLI + list(flags)), {"config": {}})
        if a.ablate_candidate:
            model.candidates = SimpleNamespace(ablate=False)
        _apply_spatial_options(model, a)
        a.iteration, a.sha256 = 6, "a" * 64
        return play.play(env, model, a, "FMN")

    return run, env, visual, actions


@pytest.mark.parametrize("goal", [True, False])
def test_terminal_or_step_limit(trial, goal, capsys):
    run, env, visual, actions = trial
    env.goal = goal
    result = run("--headless", "--steps", "2", "--full-dr")
    assert result["truncated"] is not goal
    assert result["reason"] == ("goal" if goal else "truncated")
    assert result["goal"] is result["gentle_goal"] is goal
    assert result["student_only"] and result["sha256"] == "a" * 64
    assert result["control_audit"]["teacher_commands"] == 0
    assert result["control_audit"]["student_commands"] == len(actions) == (1 if goal else 2)
    assert result["actual_dr"]["dr_command_ms_mean"] == 4
    assert result["actual_dr"]["dr_vision_delay_ms_mean"] == 60
    assert result["physics_full_probability"] == 1. and visual.episodes.light_probability == 0.
    text = capsys.readouterr().out
    assert "STUDENT ONLY" in text and json.loads(text.splitlines()[-1]) == result


def test_play_discloses_policy_override(trial, capsys):
    run, *_ = trial
    result = run("--headless", "--steps", "1", "--ablate-candidate")
    assert result["policy_mode"] == "override"
    assert result["policy_overrides"] == {"ablate_candidate": True}
    assert "OVERRIDE" in capsys.readouterr().out


@pytest.mark.parametrize("weak", ["physical", "visual"])
def test_full_dr_must_be_live_before_actuation(trial, weak):
    run, env, visual, _ = trial
    if weak == "physical":
        env.legs.dynamics.intensity.zero_()
    else:
        visual.params["strength"].zero_()
    with pytest.raises(RuntimeError, match="Full DR"):
        run("--headless", "--steps", "1", "--full-dr")
    assert env.legs.student_commands.ticks == 0


@pytest.mark.parametrize("event", ["manual_reset", "closed", "reset_and_continue"])
def test_paused_viewer_interruptions_are_recorded(monkeypatch, trial, event, capsys):
    run, env, _, actions = trial
    window = SimpleNamespace(running=True, is_running=lambda: window.running)

    def viewer(model, data, key):
        window.key = key
        return nullcontext(window)

    def show(*args, **kw):
        if len(actions) > 1:
            assert "Previous manual_reset" in args[5]
            window.running = False
        elif event == "closed":
            window.running = False
        else:
            window.key(ord("R"))

    monkeypatch.setitem(sys.modules, "tools.sim_play", SimpleNamespace(CAMERAS=(), open_viewer=viewer))
    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(MjData=lambda model: None))
    monkeypatch.setattr(play, "show", show)
    monkeypatch.setattr(play, "snapshot", lambda *args: {})
    flags = ["--paused"] if event == "reset_and_continue" else ["--once", "--paused"]
    result = run(*flags)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    expected = ["manual_reset", "closed"] if event == "reset_and_continue" else [event]
    assert [row["reason"] for row in rows] == expected
    assert all(row["truncated"] and not row["goal"] for row in rows)
    assert result["steps"] == result["control_audit"]["control_ticks"] == 0
    assert len(actions) == len(expected) and rows[-1] == result
