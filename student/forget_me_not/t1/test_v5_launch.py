"""Plan and exercise V5 launch routing without starting GPU workloads."""
from pathlib import Path
import subprocess

import pytest
import torch

from tools import mix_k_six as six
from . import distill
from .test_k_six import study as study
from .test_teacher_v2_loader import v2_checkpoint


OPTIONS = ["--v5", "--motion-k", "--trajectory-risk", "--variants", "full", "--profile", "compact"]


@pytest.mark.parametrize("gpus,mode", [("4", "single"), ("2,5", "sync")])
def test_v5_one_student(study, gpus, mode, capsys):
    argv, out, calls = study
    torch.save(v2_checkpoint(torch.load(argv[1], weights_only=True)), argv[1])
    args = [*argv[:-1], gpus, *OPTIONS]
    six.main([*args, "--plan"])
    preview = capsys.readouterr().out
    assert f"V5 {mode}" in preview and "V3 student" not in preview
    assert not calls and not out.exists()
    six.main([*args, "--run"])
    (command, kwargs), = calls
    manifest = six.batch.read(out / "manifest.json")
    job, = manifest["jobs"]
    assert manifest["v5_mode"] == job["v5_mode"] == mode
    assert manifest["v5_foot_rank"] == job["v5_foot_rank"] == "foot_toy_200ms_v1"
    assert "v4_mode" not in manifest and job["argv"] == command
    assert manifest["teacher_init_iteration"] == 24361
    assert manifest["teacher_sha256"] == six.batch.digest(out / "teacher.pt")
    opts = distill.options(command[3:])
    assert opts.v5_foot_rank and opts.v4_bias == "normal" and opts.trajectory_risk
    assert opts.out == out / "normal/train" and opts.teacher == [out / "teacher.pt"]
    assert (opts.teacher_iteration, opts.teacher_toys) == (5000, 96)
    assert opts.fresh_k == "full" and opts.risk_grad_mode == "isolated" and opts.motion_k
    assert opts.profile == "compact" and opts.progressive_dr and opts.vision_dr == "v25"
    assert not (opts.resume or opts.init_student or opts.ppo_from)
    assert (opts.steps, opts.num_envs, opts.seed, opts.until) == (128, 1024, 31517, 50000)
    ids = tuple(gpus.split(","))
    assert opts.gpus == (ids if len(ids) > 1 else ())
    assert job["global_envs"] == len(ids) * 1024 and job["steps_per_iteration"] == len(ids) * 131072
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ",".join("GPU-test-" + i for i in ids)
    assert bool(kwargs["pass_fds"]) == (mode == "single")


@pytest.mark.parametrize("extra", [[], ["--v4", "paired"], ["--teacher-iteration", "24361"],
                                   ["--profile", "paper"], ["--teacher-toys", "80"]])
def test_v5_bad_setup(study, extra):
    # The unmodified teacher fixture is from a pre-V2 run.
    argv, out, calls = study
    with pytest.raises(SystemExit) as exc:
        six.main([*argv[:-1], "0", *OPTIONS, *extra, "--run"])
    assert exc.value.code == (2 if extra else 1) and not calls and not out.exists()


def test_v5_shell_stays_local_unless_opted_in(tmp_path):
    script = Path(__file__).resolve().parents[3] / "tools/train_k_v5.sh"
    (tmp_path / "tools").mkdir()
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/t1.xml").write_text("test")
    launch = tmp_path / "tools" / script.name
    launch.write_bytes(script.read_bytes())
    teacher = tmp_path / "test teacher.pt"
    teacher.write_text("test")
    env = dict(PATH="/usr/bin:/bin", PY="echo", TEACHER=str(teacher))
    plan = subprocess.check_output(["bash", str(launch)], text=True, env=env)
    assert "--v5 " in plan and "--plan" in plan and "--run" not in plan
    assert "--teacher-iteration 5000 --teacher-toys 96" in plan and "--profile compact" in plan
    assert "--gpus 0 " in plan and "--num-envs 1024 --until 50000" in plan
    run = subprocess.check_output(["bash", str(launch), "--run"], text=True,
                                  env=dict(env, GPU="3", ENVS="256", ITERS="25", TEACHER_SHA256="a"*64))
    assert "--gpus 3 " in run and "--run" in run and "--num-envs 256 --until 25" in run
    assert "--teacher-sha256 " + "a"*64 in run
    assert "--gpus 1,5 " in subprocess.check_output(["bash", str(launch)], text=True, env=dict(env, GPUS="1,5"))
    for bad in (dict(GPU="2,3"), dict(GPU="2", GPUS="1,5")):
        assert subprocess.run(["bash", str(launch), "--run"], env=dict(env, **bad)).returncode == 2
