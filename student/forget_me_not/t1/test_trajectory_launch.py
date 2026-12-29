"""CPU-only V3 plan and launch contract. No training processes or physical GPU access."""
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess

import pytest
import torch

from tools import mix_k_six as six
from tools.k_training_check import report
from . import distill
from .test_k_six import study as study


@pytest.fixture
def team(study):
    argv, out, calls = study
    ck = torch.load(argv[1], weights_only=True)
    ck["iteration"] = 24361
    ck["task"]["toys"] = 96
    torch.save(ck, argv[1])
    return [*argv[:-1], "0,1,2,3", "--variants", "full", "--motion-k", "--trajectory-risk",
            "--teacher-iteration", "24361", "--teacher-toys", "96", "--profile", "compact"], out, calls


def test_plan_and_one_coordinator_for_all_ranks(team, capsys):
    argv, out, calls = team
    six.main([*argv, "--plan"])
    text = capsys.readouterr().out
    assert "one synchronized compact V3 student" in text and "524288 steps/iteration" in text
    assert not calls and not out.exists()
    six.main([*argv, "--run"])
    (command, kwargs), = calls
    manifest = six.batch.read(out / "manifest.json")
    job, = manifest["jobs"]
    assert job["sync_gpus"] == [0, 1, 2, 3]
    assert job["gpu_uuids"] == [f"GPU-test-{i}" for i in range(4)]
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ",".join(job["gpu_uuids"])
    assert kwargs["start_new_session"] and kwargs["pass_fds"] == ()
    assert job["global_envs"] == 4096 and job["steps_per_iteration"] == 524288
    assert job["pid"] == 1001 and job["argv"] == command
    opts = distill.options(command[3:])
    assert opts.gpus == ("0", "1", "2", "3")
    assert opts.profile == "compact" and opts.trajectory_risk and opts.risk_grad_mode == "isolated"
    assert opts.teacher == [out / "teacher.pt"]
    assert opts.teacher_sha256 == manifest["teacher_sha256"] == six.batch.digest(out / "teacher.pt")
    assert opts.until == 50000 and opts.out == out / "full/train"
    assert not (opts.resume or opts.init_student or opts.ppo_from)
    with pytest.raises(SystemExit):
        six.main([*argv, "--run"])
    assert len(calls) == 1


@pytest.mark.parametrize("blocked", ["busy", "alias", "reserved"])
def test_all_cards_checked_before_coordinator(team, monkeypatch, blocked):
    argv, out, calls = team
    with ExitStack() as stack:
        if blocked == "reserved":
            six.reserve([{"gpu": 3}], stack)
        else:
            def device(index):
                if index == 3 and blocked == "busy":
                    raise ValueError("Busy card")
                return f"GPU-test-{min(index, 2)}"

            monkeypatch.setattr(six.batch, "gpu_uuid", device)
        with pytest.raises(SystemExit):
            six.main([*argv, "--run"])
    assert not calls and not out.exists()


@pytest.mark.parametrize("extra", [["--plan", "--run"], ["--variants", "lite"], ["--variants", "full,lite"],
                                   ["--gpus", "1,3,4,1"]])
def test_invalid_plan_never_launches(team, extra):
    argv, out, calls = team
    with pytest.raises(SystemExit):
        six.main([*argv, *extra])
    assert not calls and not out.exists()


@pytest.mark.parametrize("gpu, expected", [({"GPUS": "0,2,4,7"}, "0,2,4,7"), ({"GPU": "6"}, "6")])
def test_shell_plan_passes_team_and_teacher(tmp_path, gpu, expected):
    script = Path(__file__).resolve().parents[3] / "tools/train_k_trajectory.sh"
    (tmp_path / "tools").mkdir()
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/t1.xml").write_text("test")
    launch = tmp_path / "tools" / script.name
    launch.write_bytes(script.read_bytes())
    teacher = tmp_path / "test teacher.pt"
    teacher.write_text("test")
    env = dict(PATH=os.environ["PATH"], PY="echo", TEACHER=str(teacher), **gpu)
    output = subprocess.check_output(["bash", str(launch), "--plan"], text=True, env=env)
    assert f"--gpus {expected} " in output and "--plan" in output and "--run" not in output
    assert "--teacher-iteration 24361 --teacher-toys 96" in output and "--profile compact" in output
    assert "--num-envs 1024 --until 50000" in output
    smoke = subprocess.check_output(["bash", str(launch)], env=dict(env, ENVS="128", ITERS="25"), text=True)
    assert "--num-envs 128 --until 25" in smoke and "--run" not in smoke


def test_report_separates_global_from_local(capsys):
    base = dict(world_size=4, gpu_ids=["0", "1", "2", "3"], global_envs=4096,
                rank=0, diagnostic_scope="local", global_valid_samples=524288, max_sync_fraction=.12)
    report([dict(base, iteration=i, global_steps_per_second=60000 + i) for i in (1, 3)], None)
    text = capsys.readouterr().out
    assert "4 卡同步" in text and "4096" in text and "60002" in text and "12.00%" in text
    assert "诊断仅来自 rank 0" in text
