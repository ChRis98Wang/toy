"""CPU-only V4 plans, teacher identity, paired jobs and synchronized GPU routing."""
from pathlib import Path
import subprocess

import pytest
import torch

from tools import mix_k_six as six
from . import distill
from .test_k_six import study as study


@pytest.fixture
def team(study):
    from .test_teacher_v2_loader import v2_checkpoint
    argv, out, calls = study
    ck = v2_checkpoint(torch.load(argv[1], weights_only=True))
    torch.save(ck, argv[1])
    return [*argv[:-1], "2,5", "--variants", "full", "--motion-k", "--trajectory-risk",
            "--profile", "compact", "--v4"], out, calls


@pytest.mark.parametrize("mode", ["paired", "sync"])
def test_launch_and_pinned_teacher(team, mode, capsys):
    argv, out, calls = team
    six.main([*argv, mode, "--plan"])
    preview = capsys.readouterr().out
    assert ("independent compact V4 off" if mode == "paired" else "synchronized compact V4 normal") in preview
    assert not calls and not out.exists()
    six.main([*argv, mode, "--run"])
    m = six.batch.read(out / "manifest.json")
    assert m["v4_mode"] == mode and m["teacher_iteration"] == 5000 and m["teacher_init_iteration"] == 24361
    assert m["teacher_trained_shapes"] == "mixed-v2" and m["student_shapes"] == "rich"
    assert m["teacher_sha256"] == six.batch.digest(out / "teacher.pt")
    labels = ["off", "normal"] if mode == "paired" else ["normal"]
    for i, (label, job, (cmd, kw)) in enumerate(zip(labels, m["jobs"], calls, strict=True)):
        assert job["variant"] == job["v4_bias"] == label
        assert job["k_inputs"] == "full" and job["v4_mode"] == mode
        assert job["argv"] == cmd and kw["start_new_session"]
        assert six.batch.read(out / label / "manifest.json")["pid"] == job["pid"]
        opts = distill.options(cmd[3:])
        assert opts.teacher == [out / "teacher.pt"] and opts.teacher_sha256 == m["teacher_sha256"]
        assert (opts.teacher_iteration, opts.teacher_toys) == (5000, 96)
        assert opts.v4_bias == label and opts.out == out / label / "train"
        assert opts.fresh_k == "full" and opts.trajectory_risk and opts.risk_grad_mode == "isolated"
        assert opts.profile == "compact" and opts.vision_dr == "v25" and opts.progressive_dr
        assert not (opts.resume or opts.init_student or opts.ppo_from)
        assert (opts.steps, opts.num_envs, opts.seed, opts.layout_iters, opts.until) == (128, 1024, 31517, 25, 50000)
        if mode == "paired":
            uid = f"GPU-test-{[2, 5][i]}"
            assert not opts.gpus and kw["pass_fds"] and job["gpu_uuid"] == kw["env"]["CUDA_VISIBLE_DEVICES"] == uid
        else:
            assert opts.gpus == ("2", "5") and not kw["pass_fds"]
            assert kw["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-test-2,GPU-test-5"
            assert job["global_envs"] == 2048 and job["steps_per_iteration"] == 262144
    if mode == "paired":
        def common(cmd):
            return [s for j, s in enumerate(cmd) if j == 0 or cmd[j - 1] not in ("--v4-bias", "--out")]
        assert common(calls[0][0]) == common(calls[1][0])
    with pytest.raises(SystemExit):
        six.main([*argv, mode, "--run"])
    assert len(calls) == len(labels)


@pytest.mark.parametrize("mode", ["paired", "sync"])
def test_second_card_busy_blocks_both(team, mode, monkeypatch):
    argv, out, calls = team

    def busy(gpu):
        if gpu == 5:
            raise ValueError("GPU busy")
        return f"GPU-test-{gpu}"

    monkeypatch.setattr(six.batch, "gpu_uuid", busy)
    with pytest.raises(SystemExit):
        six.main([*argv, mode, "--run"])
    assert not calls and not out.exists()


def test_legacy_teacher_with_correct_iteration_still_rejected(study):
    argv, out, calls = study
    ck = torch.load(argv[1], weights_only=True)
    ck["iteration"], ck["task"]["toys"] = 5000, 96
    torch.save(ck, argv[1])
    with pytest.raises(SystemExit):
        six.main([*argv[:-1], "0,1", "--variants", "full", "--motion-k", "--trajectory-risk",
                  "--profile", "compact", "--v4", "paired", "--run"])
    assert not calls and not out.exists()


@pytest.mark.parametrize("extra", [["--gpus", "1"], ["--gpus", "1,2,3"], ["--gpus", "2,02"],
                                   ["--profile", "paper"], ["--teacher-iteration", "24361"],
                                   ["--teacher-toys", "80"], ["--variants", "lite"]])
def test_reject_misconfigured_v4(study, extra):
    argv, out, calls = study
    with pytest.raises(SystemExit) as exc:
        six.main([*argv[:-1], "2,3", "--variants", "full", "--motion-k", "--trajectory-risk",
                  "--profile", "compact", "--v4", "sync", *extra, "--run"])
    assert exc.value.code == 2 and not calls and not out.exists()


def test_v4_shell_default_is_dry_sync(tmp_path):
    script = Path(__file__).resolve().parents[3] / "tools/train_k_v4.sh"
    (tmp_path / "tools").mkdir()
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/t1.xml").write_text("test")
    launch = tmp_path / "tools" / script.name
    launch.write_bytes(script.read_bytes())
    teacher = tmp_path / "test teacher.pt"
    teacher.write_text("test")
    env = dict(PATH="/usr/bin:/bin", PY="echo", GPUS="2,5", TEACHER=str(teacher))
    plan = subprocess.check_output(["bash", str(launch)], text=True, env=env)
    assert "--v4 sync" in plan and "--plan" in plan and "--run" not in plan
    assert "--teacher-iteration 5000 --teacher-toys 96" in plan and "--profile compact" in plan
    assert "--gpus 2,5" in plan and "--num-envs 1024 --until 50000" in plan
    run = subprocess.check_output(["bash", str(launch), "--run"], text=True,
                                  env=dict(env, MODE="sync", ENVS="256", ITERS="25", TEACHER_SHA256="a"*64))
    assert "--v4 sync" in run and "--run" in run and "--num-envs 256 --until 25" in run
    assert "--teacher-sha256 " + "a"*64 in run
