"""No GPU, Lab or trainer needed. Exercise real launches against a fake nvidia-smi."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools import toy_gpu_queue as queue


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(queue.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,3")
    return tmp_path / "study"


def test_cpu_plan_only(study, monkeypatch):
    jobs = [["bash", "distill.sh", mode, "--out", f"study/{mode}"]
            for mode in ("rl-finetune", "rl-gait", "fresh-k")]
    jobs.append(["python", "-m", "tools.strict_timed", "--device=cuda:0", "--out=study/teacher"])
    Path("jobs.json").write_text(json.dumps(jobs))
    monkeypatch.setattr(queue.batch, "gpu_uuid", lambda *_: pytest.fail("plan touched GPU"))
    queue.main(["--jobs", "jobs.json", "--gpus", "1,3", "--out", "study"])
    assert not study.exists()


@pytest.mark.parametrize("spec", ["", "3,3", "1,01", "1,-1", "other", "1,4", "1,"])
def test_gpu_validation(study, spec):
    with pytest.raises(ValueError):
        queue.gpu_list(spec)


@pytest.mark.parametrize("jobs", [
    [], ["bash distill.sh rl-gait"], [[]], [["python", 123]],
    [["python"]], [["python", "--out"]], [["python", "--out", "a", "--out=b"]],
    [["python", "--out=a"], ["python", "--out", "./a"]],
    [["python", "--out=a"], ["python", "--out=a/b"]],
    [["python", "--out=study/logs"]], [["python", "--out=study"]],
    [["bash", "-lc", "echo ignored", "--out=a"]],
    [["python", "--device", "cuda:3", "--out=a"]],
    [["python", "--device=cpu", "--out=a"]],
    [["python", "--gpus=1,3", "--out=a"]],
    [["env", "CUDA_VISIBLE_DEVICES=3", "python", "--out=a"]],
])
def test_bad_jobs(study, jobs):
    with pytest.raises(ValueError):
        queue.plan(jobs, study)


def test_refuse_existing_and_busy_before_launch(study, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("spawned a worker"))
    Path("old").mkdir()
    with pytest.raises(ValueError, match="new output"):
        queue.plan([["python", "--out=old"]], study)
    jobs = queue.plan([["python", "--out=new"]], study)
    def smi(cmd, **kwargs):
        if "--query-compute-apps=pid" in cmd:
            return "4321" if cmd[2] == "3" else ""
        return f"GPU-{cmd[2]}, 100, 100"

    monkeypatch.setattr(subprocess, "check_output", smi)
    with pytest.raises(ValueError, match="busy"):
        queue.run(jobs, [1, 3], study, 1)
    with queue.ExitStack() as stack:
        queue._lock(stack, "GPU-1")
        with pytest.raises(ValueError, match="reserved"):
            queue.run(jobs, [1], study, 1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-other")
    with pytest.raises(ValueError, match="outside"):
        queue.run(jobs, [1], study, 1)
    assert not study.exists()


def test_async_reuse_logs_and_failure(study, monkeypatch):
    monkeypatch.setattr(queue.batch, "gpu_uuid", lambda i: f"GPU-{i}")
    monkeypatch.setenv("OMP_NUM_THREADS", "97")
    worker = """
import os, pathlib, sys, time
out = pathlib.Path(sys.argv[-1])
out.mkdir()
print(os.environ["CUDA_VISIBLE_DEVICES"], os.environ["OMP_NUM_THREADS"], os.environ["MKL_NUM_THREADS"])
if out.name == 'slow':
    start = time.monotonic()
    while not pathlib.Path('last').exists():
        assert time.monotonic() - start < 6
        time.sleep(.025)
if out.name == 'fail':
    sys.exit(7)
"""
    jobs = queue.plan([[sys.executable, "-c", worker, "--out", dest] for dest in ("slow", "fail", "last")], study)
    assert not queue.run(jobs, [1, 3], study, 2)
    result = json.loads((study / "summary.json").read_text())
    assert result["queue_pid"] == os.getpid() and result["elapsed_s"] > 0
    assert [j["exit_code"] for j in result["jobs"]] == [0, 7, 0]
    assert [j["gpu"] for j in result["jobs"]] == [1, 3, 3]
    assert len({j["pid"] for j in result["jobs"]}) == 3
    for job in result["jobs"]:
        assert Path(job["log"]).read_text().strip() == job["gpu_uuid"] + " 2 2"
        assert job["elapsed_s"] > 0
    assert os.environ["OMP_NUM_THREADS"] == "97"


def test_gpu_taken_after_reservation(study, monkeypatch):
    queries = iter(("GPU-1", "GPU-3", "GPU-replaced", "GPU-3"))
    monkeypatch.setattr(queue.batch, "gpu_uuid", lambda *_: next(queries))
    jobs = queue.plan([[sys.executable, "-c", "print('ok')", "--out=only"]], study)
    assert queue.run(jobs, [1, 3], study, 1)
    assert jobs[0]["gpu"] == 3


def test_bad_entrypoint_reports_failure(study, monkeypatch):
    monkeypatch.setattr(queue.batch, "gpu_uuid", lambda *_: "GPU-1")
    Path("jobs.json").write_text(json.dumps([["./missing-program", "--out=only"]]))
    with pytest.raises(SystemExit) as exc:
        queue.main(["--jobs", "jobs.json", "--gpus", "1", "--out", "study", "--run"])
    assert exc.value.code == 1
    row, = json.loads((study / "summary.json").read_text())["jobs"]
    assert row["status"] == "failed" and row["exit_code"] is None and "missing-program" in row["error"]
