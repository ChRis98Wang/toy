"""Verify the fresh K warning study without starting GPU processes."""
from pathlib import Path

import pytest
import torch

from tools import mix_k_six as six

from . import distill
from .test_k_six import study as study


@pytest.mark.parametrize(("gpus", "modes", "warning"), [
    ("1,3,4,5,6,7", "full,lite,memory,space,lead,lead-space", True),
    ("6,1", "lead,full", True),
    ("4", "memory", False),
])
def test_custom_plan(study, monkeypatch, capsys, gpus, modes, warning):
    argv, out, calls = study
    teacher = torch.load(argv[1], weights_only=True)
    teacher["iteration"] = 24361
    teacher["task"]["toys"] = 96
    torch.save(teacher, argv[1])
    argv[argv.index("--gpus") + 1] = gpus
    argv.extend(["--variants", modes, "--teacher-iteration", "24361"])
    if warning:
        argv.append("--early-warning")
    plans = []
    monkeypatch.setattr(six, "run", plans.append)
    six.main(argv)
    summary = capsys.readouterr().out
    assert "CPU plan only" in summary and ("early warning enabled" in summary) == warning
    assert not plans and not out.exists()
    six.main([*argv, "--run"])
    assert not calls and not out.exists()
    for job, gpu, mode in zip(plans[0]["jobs"], gpus.split(","), modes.split(","), strict=True):
        assert job["gpu"] == int(gpu) and job["variant"] == mode
        assert Path(job["log"]) == out / mode / "train.log"
        options = distill.options(job["argv"][3:])
        assert options.fresh_k == mode and options.out == out / mode / "train"
        assert options.early_warning is warning
        assert options.teacher_iteration == 24361
        assert options.vision_dr == "v25" and options.progressive_dr
        assert not (options.resume or options.init_student or options.ppo_from)


@pytest.mark.parametrize(("gpus", "modes"), [
    ("1,3", "full"), ("1", "lite,memory"), ("1,01", "full,lite"),
    ("1,3", "full, full"), ("4", "../memory"), ("4", "/tmp/full"),
    ("4", ""), ("4,5", "lead,"), ("1,3", "lite,unknown"),
])
def test_bad_assignments_rejected_before_preflight(tmp_path, monkeypatch, gpus, modes):
    monkeypatch.setattr(six, "plan", lambda args: pytest.fail("invalid assignment reached preflight"))
    with pytest.raises(SystemExit) as error:
        six.main(["--teacher", "unused", "--out", str(tmp_path / "new"), "--gpus", gpus,
                  "--variants", modes, "--early-warning", "--run"])
    assert error.value.code == 2


@pytest.mark.parametrize("symlink", [True, False])
def test_new_modes_keep_output_protection(study, symlink):
    argv, out, calls = study
    if symlink:
        out.symlink_to(out.parent / "missing", target_is_directory=True)
    else:
        out.mkdir()
    argv[argv.index("--gpus") + 1] = "4"
    with pytest.raises(SystemExit) as error:
        six.main([*argv, "--variants", "memory", "--early-warning", "--run"])
    assert error.value.code == 1 and not calls
