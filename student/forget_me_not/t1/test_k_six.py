"""CPU-only fresh K launch verification. Never starts a real training process."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from t1.domain import checkpoint_config
from t1.gait import gait_settings
from tools import mix_k_six as six

from . import distill

MODES = ("full", "lite", "pure", "space", "lead", "lead-space")
GPUS = "1,3,4,5,6,7"


@pytest.fixture
def study(tmp_path, monkeypatch):
    pytest.importorskip("warp")
    pytest.importorskip("mujoco")
    from t1.eth.foothold import FootholdPredictor
    from t1.eth.networks import Policy

    teacher = tmp_path / "test teacher.pt"
    ck = dict(format="qyro_t1_tgi_v1", iteration=22408, task=dict(toys=80, **gait_settings("trot-precision")),
              domain=checkpoint_config("deploy"), waypoint_mode="fan", continue_on_contact=True,
              wheel_kd=.5, toy_limit_n=.5, warmup=dict(wm_only_iters=100, fpm_bootstrap=200),
              record=dict(toy_shapes="rich", adaptive_speed=True, finish_lead_m=.15, fan_fov_deg=112),
              learner=dict(action_contract="world_ik_v1", fpm_active=True,
                           policy=Policy(56, 340, (512, 256, 128)).state_dict(),
                           fpm=FootholdPredictor(56, (128, 128)).state_dict()))
    torch.save(ck, teacher)
    out = tmp_path / "six fresh"
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/t1.xml").write_text("test robot")
    monkeypatch.setattr(six, "ROOT", tmp_path)
    monkeypatch.setattr(distill, "resolve_toy", lambda root: root)
    monkeypatch.setattr(six.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(six.batch, "gpu_uuid", lambda gpu: f"GPU-test-{gpu}")
    calls = []

    def spawn(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(pid=1000 + len(calls))

    monkeypatch.setattr(six.subprocess, "Popen", spawn)
    return ["--teacher", str(teacher), "--out", str(out), "--gpus", GPUS], out, calls


def test_preflight_is_dry_and_launch_pins_one_teacher(study, capsys):
    argv, out, calls = study
    six.main(argv)
    assert "CPU plan only" in capsys.readouterr().out
    assert not calls and not out.exists()
    six.main([*argv, "--run"])
    assert len(calls) == 6
    manifest = six.batch.read(out / "manifest.json")
    sha = six.batch.digest(Path(argv[1]))
    assert manifest["teacher_sha256"] == six.batch.digest(out / "teacher.pt") == sha
    for mode, gpu, job, (cmd, kw) in zip(MODES, GPUS.split(","), manifest["jobs"], calls, strict=True):
        assert job["variant"] == mode and job["argv"] == cmd and job["gpu"] == int(gpu)
        assert kw["env"]["CUDA_VISIBLE_DEVICES"] == f"GPU-test-{gpu}" and kw["pass_fds"]
        assert kw["start_new_session"] and (out / mode / "train.log").is_file()
        assert six.batch.read(out / mode / "manifest.json") == dict(job, teacher_sha256=sha)
        assert cmd[1:3] == ["-m", "forget_me_not.t1.distill"]
        opts = distill.options(cmd[3:])
        assert opts.teacher == [out / "teacher.pt"] and opts.teacher_sha256 == sha
        assert not (opts.resume or opts.init_student or opts.ppo_from or opts.stop_after)
        assert opts.fresh_k == mode and opts.out == out / mode / "train"
        assert opts.vision_dr == "v25" and opts.progressive_dr and opts.fast_distill
        assert opts.progressive_timeout is False
        assert (opts.steps, opts.num_envs, opts.seed, opts.layout_iters, opts.until) == (128, 1024, 31517, 25, 50000)
    with pytest.raises(SystemExit):
        six.main([*argv, "--run"])
    assert len(calls) == 6 and six.batch.read(out / "manifest.json") == manifest


@pytest.mark.parametrize("bad", ["1,3,4,5,6", "1,3,4,5,6,06", "1,3,4,5,6,-7", "1,3,4,5,6,", "0,1,2,3,4,5,6"])
def test_reject_bad_cards(bad):
    with pytest.raises(SystemExit):
        six.main(["--teacher", "unused", "--out", "unused", "--gpus", bad, "--run"])


@pytest.mark.parametrize("failure", ["busy", "alias", "replacement"])
def test_all_cards_checked_before_launch(study, monkeypatch, failure):
    argv, out, calls = study
    seen = []

    def device(gpu):
        seen.append(gpu)
        if gpu == 7:
            if failure == "busy":
                raise ValueError("GPU 7 is busy")
            if failure == "alias":
                return "GPU-test-6"
            if seen.count(gpu) == 2:
                return "GPU-different"
        return f"GPU-test-{gpu}"

    monkeypatch.setattr(six.batch, "gpu_uuid", device)
    with pytest.raises(SystemExit):
        six.main([*argv, "--run"])
    assert not calls and not list(out.glob("*/train.log"))
    if failure != "replacement":
        assert not out.exists()


def test_teacher_contract_and_identity_checked_on_cpu(study, monkeypatch):
    argv, out, calls = study
    teacher = Path(argv[1])
    monkeypatch.setattr(six.batch, "pin", lambda source, dest: dest.write_bytes(b"changed"))
    with pytest.raises(SystemExit):
        six.main([*argv, "--run"])
    assert not calls
    torch.save({"format": "student"}, teacher)
    with pytest.raises(SystemExit):
        six.main(["--teacher", str(teacher), "--out", str(out.parent / "unused"), "--gpus", GPUS])


def test_frozen_clock_mismatch_does_not_launch(study):
    argv, out, calls = study
    ck = torch.load(argv[1], weights_only=True)
    ck["record"]["episode_seconds"] = 22
    torch.save(ck, argv[1])
    with pytest.raises(SystemExit):
        six.main([*argv, "--run"])
    assert not calls and not out.exists()


def test_reference_pins_checked_on_plan_and_run(study):
    argv, out, calls = study
    teacher = Path(argv[1])
    sha = six.batch.digest(teacher)
    pinned = [*argv, "--teacher-iteration", "22408", "--teacher-sha256", sha]
    for mode in ([], ["--run"]):
        for flag, mismatch in (("--teacher-iteration", "24361"), ("--teacher-sha256", "0" * 64)):
            with pytest.raises(SystemExit) as exc:
                six.main([*argv, flag, mismatch, *mode])
            assert exc.value.code == 1
            assert not calls and not out.exists()
    six.main(pinned)
    assert not calls and not out.exists()
    six.main([*pinned, "--run"])
    assert len(calls) == 6
    for cmd, _ in calls:
        opts = distill.options(cmd[3:])
        assert opts.teacher_iteration == 22408 and opts.teacher_sha256 == sha
