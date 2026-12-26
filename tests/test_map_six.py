"""CPU-only checks for operator-driven parallel experiments."""
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools import map_six as six


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    args = SimpleNamespace(previous=tmp_path / "original", out=tmp_path / "study", seed=990101,
                           through=2400, policy="fixed-budget", gpus=list(six.SLOTS))
    for name in ("E", "I"):
        f = args.previous / name / "report-1800.json"
        f.parent.mkdir(parents=True)
        f.touch()
    monkeypatch.setattr(six.timeline, "verify_training", Mock())
    monkeypatch.setattr(six.timeline, "inputs", lambda src, *a, **kw: dict(original_checkpoint=src.name))
    return args


def test_launch_six_and_partial(prepared, monkeypatch):
    jobs, pending = six.jobs(prepared)
    assert not pending and set(jobs) == {1, 3, 4, 5, 6, 7}
    for group, gpus in (("I", (5, 6, 7)), ("E", (1, 4, 3))):
        for gpu, arm in zip(gpus, six.timeline.ARMS, strict=True):
            argv = jobs[gpu]
            assert argv[argv.index("--expected-checkpoint") + 1] == group
            assert argv[argv.index("--arm") + 1] == arm
            assert Path(argv[argv.index("--out") + 1]) == prepared.out / f"{group}-{arm}"
            assert "--registry" in argv and "fixed-budget" in argv
    (prepared.previous / "E/report-1800.json").unlink()
    partial, pending = six.jobs(prepared)
    assert pending == {"E"} and set(partial) == {5, 6, 7}
    # A failing arm does not restart itself or terminate the remaining simulations.
    monkeypatch.setattr(six.batch, "gpu_uuid", lambda gpu: f"GPU-{gpu}")
    called = []

    def mock_run(argv, *, cwd, check):
        gpu = int(argv[argv.index("--gpu") + 1])
        called.append(gpu)
        if gpu == 6:
            raise subprocess.CalledProcessError(2, argv)
    monkeypatch.setattr(six.subprocess, "run", mock_run)
    assert six.run(partial, prepared.out) == [6]
    assert sorted(called) == [5, 6, 7]


def test_pin_and_unique_devices(prepared, monkeypatch):
    jobs, _ = six.jobs(prepared)
    monkeypatch.setattr(six.batch, "gpu_uuid", lambda _: "GPU-duplicates")
    with pytest.raises(ValueError, match="duplicate"):
        six.run(jobs, prepared.out)
    assert not prepared.out.exists()
    monkeypatch.setattr(six.timeline, "inputs", lambda *a, **kw: dict(original_checkpoint=kw["arm"]))
    with pytest.raises(ValueError, match="changed"):
        six.jobs(prepared)
    prepared.gpus = [5, 5]
    with pytest.raises(ValueError, match="duplicates"):
        six.jobs(prepared)


def test_fade_launch_pin_and_registry(prepared):
    prepared.suite = "fade"
    jobs, pending = six.jobs(prepared)
    assert not pending
    expected = {1: "E-anchored", 3: "I-single-lock", 4: "I-single-lock-fade",
                5: "I-legacy", 6: "I-anchored", 7: "I-anchored-fade"}
    assert set(jobs) == set(expected)
    for gpu, argv in jobs.items():
        src, arm = expected[gpu].split("-", 1)
        assert argv[argv.index("--suite") + 1] == "fade"
        assert argv[argv.index("--arm") + 1] == arm
        assert argv[argv.index("--expected-checkpoint") + 1] == src
        assert Path(argv[argv.index("--out") + 1]).name == expected[gpu]
    prepared.out.mkdir()
    six.map_six_report.publish(prepared.out, "fade")
    six.map_six_report.publish(prepared.out, "fade")
    with pytest.raises(ValueError, match="suite"):
        six.map_six_report.publish(prepared.out, "map")
    (prepared.previous / "E/report-1800.json").unlink()
    partial, pending = six.jobs(prepared)
    assert set(partial) == {3, 4, 5, 6, 7} and pending == {"E"}


def test_shell_contract(tmp_path):
    # Only replace the Python entry point in an isolated checkout.
    import os
    from shutil import copy
    tools = tmp_path / "fake checkout/tools"
    tools.mkdir(parents=True)
    launcher = copy(six.timeline.ROOT / "tools/map_six.sh", tools)
    trial = tmp_path / "previous"
    xml = trial / "I/code/assets/t1.xml"
    xml.parent.mkdir(parents=True)
    xml.write_text("private")
    py = tmp_path / "lab-python"
    py.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    py.chmod(0o755)
    for _ in range(2):
        result = subprocess.check_output(["bash", launcher, trial, tmp_path / "out", "50000", "6", "5"],
                                         env=dict(os.environ, PY=str(py)), text=True)
        assert result.splitlines() == ["-m", "tools.map_six", "run", "--previous", str(trial),
                                       "--out", str(tmp_path / "out"), "--policy", "fixed-budget",
                                       "--through", "50000", "--gpus", "6", "5"]
    assert (tools.parent / "assets/t1.xml").resolve() == xml
    fade = copy(six.timeline.ROOT / "tools/fade_six.sh", tools)
    default = subprocess.check_output(["bash", fade, trial, tmp_path / "new out"],
                                      env=dict(os.environ, PY=str(py)), text=True)
    assert default.splitlines() == ["-m", "tools.map_six", "run", "--suite", "fade",
                                    "--previous", str(trial), "--out", str(tmp_path / "new out"),
                                    "--policy", "fixed-budget", "--through", "2400"]
    cmd = ["bash", fade, "--continuous", trial, tmp_path / "direct"]
    env = dict(os.environ, PY=str(py))
    assert subprocess.run(cmd, env=env, capture_output=True).returncode != 0
    direct = subprocess.check_output([*cmd, "6000", "1", "7"], env=env, text=True)
    assert direct.splitlines() == ["-m", "tools.map_six", "run", "--suite", "fade", "--continuous",
                                   "--previous", str(trial), "--out", str(tmp_path / "direct"),
                                   "--policy", "fixed-budget", "--through", "6000", "--gpus", "1", "7"]


def test_continuous_six_targets(prepared):
    prepared.suite, prepared.continuous, prepared.through = "fade", True, 6000
    jobs, pending = six.jobs(prepared)
    assert set(jobs) == {1, 3, 4, 5, 6, 7} and not pending
    for argv in jobs.values():
        assert "--continuous" in argv and argv[argv.index("--through") + 1] == "6000"

    dst = prepared.out / "I-single-lock"
    (dst / "train-6000").mkdir(parents=True)
    prepared.through = 50000
    with pytest.raises(ValueError, match="interrupted target 6000"):
        six.jobs(prepared)
    (dst / "timeline-6000.json").touch()
    assert six.timeline.continuous_targets(dst, 50000) == (6000, 50000)
    with pytest.raises(ValueError, match="rewind"):
        six.timeline.continuous_targets(dst, 3000)


def test_continuous_refuses_screened_study(tmp_path):
    with pytest.raises(ValueError, match="fixed-budget"):
        six.timeline.inputs(tmp_path / "I", tmp_path / "out", 990101, "screened", continuous=True)
