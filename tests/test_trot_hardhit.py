import os
import shlex
import sys
from unittest.mock import Mock

import pytest
import torch

from t1.domain import pack_checkpoint
from t1.gait import gait_settings
from t1.physics_context import PHYSICS_DIM
from tools import strict_timed, trot_hardhit as trial


@pytest.fixture
def teacher():
    return dict(
        **pack_checkpoint("deploy"), format="qyro_t1_tgi_v1", iteration=23350, hidden=1024,
        backend="isaaclab", lab_task="trot-waypoint-c-dr", wheel_kd=.5,
        task=dict(toys=80, **gait_settings("trot-precision")), toy_limit_n=.5,
        continue_on_contact=True, waypoint_mode="fan",
        contact_curriculum=dict(mode="progressive", level=6, layout=141),
        learner=dict(physics_mode="timed", physics_dim=PHYSICS_DIM, physics_version=1,
                     action_contract="world_ik_v1", fpm_active=True, wheel_wm_version=1,
                     policy={"obs_norm.mean": torch.zeros(56), "extra_norm.mean": torch.zeros(340)},
                     wm={}, fpm={}, contact_risk={}, critic={}),
        record=dict(seed=2141, toys=80, actor_lr=1e-5, reward_profile="stable-progress",
                    risk_feedback="on", contact_cost_scale=1., gait_cost_scale=1., event_weight=3.75,
                    precision_weight=.25, deadline_weight=0., hard_hit_weight=0., adaptive_speed=True,
                    teacher_speed=1., teacher_speed_cap=1., speed_ramp_windows=3,
                    fan_fov_deg=112, finish_lead_m=.15, toy_shapes="rich"),
    )


def test_default_check_only(tmp_path, teacher, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    trial.CHECKPOINT.parent.mkdir(parents=True)
    torch.save(teacher, trial.CHECKPOINT)
    monkeypatch.setattr(os, "execve", Mock(side_effect=AssertionError))
    trial.main(["--check-only", "--out", "new experiment"])
    lines = capsys.readouterr().out.splitlines()
    assert "seed 2142" in lines[0] and not (tmp_path / "new experiment").exists()
    cmd = shlex.split(lines[-1])
    assert cmd[-1] == "new experiment" and cmd[cmd.index("--contact-cone") + 1] == "pyramidal"
    assert cmd[cmd.index("--hard-hit-model") + 1] == "closing"


@pytest.mark.parametrize("mode,model,weight", [("closing", "closing", 1), ("gap", "gap", 1), ("control", "gap", 0)])
def test_trial_command_reaches_real_parser(tmp_path, teacher, mode, model, weight, monkeypatch):
    teacher["record"]["contact_cone"] = "elliptic"
    path, out = tmp_path / "teacher.pt", tmp_path / "new"
    torch.save(teacher, path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")
    launch = Mock()
    monkeypatch.setattr(os, "execve", launch)
    argv = ["--checkpoint", str(path), "--out", str(out), "--mode", mode]
    trial.main(argv)
    python, cmd, env = launch.call_args.args
    assert python == sys.executable and cmd[:3] == [python, "-m", "tools.strict_timed"]
    assert env["CUDA_VISIBLE_DEVICES"] == "4" and env["IMAGINATION_MICROBATCH"] == "2048"
    assert out.is_dir()
    with pytest.raises(SystemExit):
        trial.main(argv)
    launch.assert_called_once()

    # Stop at the end of argument validation, before loading the robot or starting CUDA.
    configure = strict_timed.waypoint_trial.configure_teacher

    def verify(args, ck):
        configure(args, ck)
        assert ck is None and args.init_from == path and args.backend == "isaaclab"
        assert args.contact_cone == "elliptic" and args.lab_graph and args.fpm_bootstrap == 0
        assert (args.hard_hit_model, args.hard_hit_weight) == (model, weight)
        assert args.teacher_speed == 1. and args.gait == "trot-precision" and args.snapshot_at == 3000
        raise StopIteration

    monkeypatch.setattr(sys, "argv", cmd[2:])
    monkeypatch.setattr(strict_timed.waypoint_trial, "configure_teacher", verify)
    for key in trial.ENV:
        monkeypatch.setenv(key, env[key])
    with pytest.raises(StopIteration):
        strict_timed.main()


@pytest.mark.parametrize("key,change", [
    ("record", dict(adaptive_speed=False)), ("record", dict(precision_weight=0.)),
    ("domain", dict(profile="pilot")), ("contact_curriculum", dict(level=5)),
    ("learner", dict(physics_mode="baseline")), ("task", dict(gait="cat-smooth")),
])
def test_incompatible_source(tmp_path, teacher, key, change):
    path = tmp_path / "teacher.pt"
    teacher[key].update(change)
    torch.save(teacher, path)
    with pytest.raises(ValueError):
        trial.preflight(path, 23350)


def test_iteration_guard(tmp_path, teacher):
    path = tmp_path / "teacher.pt"
    torch.save(dict(teacher, iteration=22408), path)
    with pytest.raises(ValueError, match="23350"):
        trial.preflight(path, 23350)
    assert trial.preflight(path, 22408) == ("pyramidal", 2142)


def test_v2_transfer_uses_precision_trot_and_preserves_head(tmp_path, teacher, monkeypatch, capsys):
    from tools import teacher_v2
    from t1.warmup import Warmup
    teacher.update(iteration=24361)
    teacher["contact_curriculum"].update(level=7)
    teacher["task"].update(toys=96)
    teacher["record"].update(toys=96, contact_cone="elliptic", hard_hit_model="closing", hard_hit_weight=1.)
    teacher["learner"]["hard_risk"] = {"raw_speed": torch.zeros(1)}
    path, out = tmp_path / "teacher.pt", tmp_path / "transfer"
    torch.save(teacher, path)
    teacher_v2.main(["check", "--checkpoint", str(path), "--out", str(out)])
    assert not out.exists()
    cmd = shlex.split(capsys.readouterr().out.splitlines()[-1])
    configure = strict_timed.waypoint_trial.configure_teacher

    def stop_after_parse(args, ck):
        configure(args, ck)
        assert not ck and args.init_from == path and args.backend == "isaaclab"
        assert args.gait == "trot-precision" and args.lab_task == "trot-waypoint-c-dr"
        assert args.teacher_v2 and args.toy_shapes == "mixed-v2" and args.adaptive_speed
        assert args.teacher_speed == 1 and args.fan_fov_deg == 112 and args.finish_lead_m == .15
        assert args.contact_cone == "elliptic" and args.hard_hit_model == "closing" and args.hard_hit_weight == 1
        assert args.precision_weight == .25 and args.dr_profile == "deploy" and args.max_iters == 5000
        assert args.fpm_bootstrap == 0 and Warmup.resolve(args, ck).wm_only_iters == 300
        raise StopIteration

    monkeypatch.setattr(sys, "argv", cmd[cmd.index("tools.strict_timed"):])
    monkeypatch.setattr(strict_timed.waypoint_trial, "configure_teacher", stop_after_parse)
    for k, v in teacher_v2.ENV.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(StopIteration):
        strict_timed.main()
    for change in (dict(init_iteration=24361, iteration=1200, record=dict(teacher["record"], teacher_v2=True)),
                   dict(iteration=22408), dict(task=dict(teacher["task"], gait="cat-smooth")),
                   dict(lab_task="cat-waypoint-c-dr"), dict(task=dict(teacher["task"], duty=.5))):
        torch.save(dict(teacher, **change), path)
        with pytest.raises(ValueError):
            teacher_v2.inspect(path, source=True)
    torch.save(dict(teacher, iteration=5000, init_iteration=24361,
                    record=dict(teacher["record"], teacher_v2=True, toy_shapes="mixed-v2")), path)
    assert teacher_v2.inspect(path, source=False)["iteration"] == 5000
