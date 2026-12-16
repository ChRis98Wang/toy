"""Sweep orchestration checks. No Isaac, GPU or real training data required."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from planc_ppo import benchmark


@pytest.fixture
def simulate(monkeypatch):
    calls = []

    def child(args, stdout, stderr, check):
        assert args[:6] == [sys.executable, "-m", "planc_ppo.train", "--task",
                            "QYRO-T1-PLANC-Teacher-v0", "--profile"]
        assert stderr == subprocess.STDOUT and not check
        path = Path(args[args.index("--out") + 1])
        n = int(args[args.index("--num-envs") + 1])
        count = int(args[args.index("--iters") + 1])
        calls.append((n, count))
        print("synthetic log", file=stdout)
        if n == 1024:
            return subprocess.CompletedProcess(args, 1)
        config = dict(stage="teacher", domain="isaaclab", physics_hz=500, control_hz=50,
                      device="cuda:0", num_envs=n, experiment=dict(profile=True, startup_s=7.))
        (path / "experiment.json").write_text(json.dumps(config))
        with (path / "metrics.jsonl").open("w") as f:
            for i in range(1, count + 1):
                row = {k: 1. for k in benchmark.TIMES}
                row.update(num_envs=n, iteration=i, steps_per_env=24, grad_norm=.1,
                           iter_ms=500 if i == 1 else i * 10., peak_cuda_mib=999 if i == 1 else 200+i)
                if i == 2:
                    del row["candidate_ms"], row["force_ms"]
                print(json.dumps(row), file=f)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(benchmark.subprocess, "run", child)
    return calls


def test_sweep_and_aggregate_after_warmup(tmp_path, simulate):
    root = tmp_path / "bench"
    forwarded = ["--asset", "model dir/file.usd", "--device", "cuda:0", "--toys", "16"]
    assert benchmark.main(["--out", str(root), "--sizes", "128", "--warmup", "1",
                           "--iters", "2", *forwarded]) == 0
    assert simulate == [(64, 1), (128, 3)]
    smoke, result = json.loads((root / "summary.json").read_text())["results"]
    assert smoke["mean"]["iter_ms"] == 500 and result["mean"]["iter_ms"] == 25
    assert result["argv"][-len(forwarded):] == forwarded
    assert result["real_steps_per_s"] == 128 * 24 * 2 / .05
    assert result["peak_cuda_mib"] == 203
    assert result["timed_updates"]["force_ms"] == 1
    assert result["mean"]["candidate_ms"] == .5
    assert result["mean"]["physics_ms"] == 1.
    with pytest.raises(SystemExit):
        benchmark.main(["--out", str(root)])


def test_failed_size_keeps_log_and_other_sizes(tmp_path, simulate):
    root = tmp_path / "bench"
    assert benchmark.main(["--out", str(root)]) == 1
    assert simulate == [(64, 1), (512, 7), (1024, 7), (2048, 7), (4096, 7)]
    results = json.loads((root / "summary.json").read_text())["results"]
    assert [r["ok"] for r in results] == [True, True, False, True, True]
    assert results[2]["returncode"] == 1
    assert (root / "env1024/process.log").read_text().strip() == "synthetic log"


def test_invalid_metrics_stop_at_smoke(tmp_path, monkeypatch):
    def broken(args, **kwargs):
        path = Path(args[args.index("--out") + 1])
        (path / "experiment.json").write_text("truncated")
        return subprocess.CompletedProcess(args, 0)

    root = tmp_path / "bench"
    monkeypatch.setattr(benchmark.subprocess, "run", broken)
    assert benchmark.main(["--out", str(root)]) == 1
    results = json.loads((root / "summary.json").read_text())["results"]
    assert len(results) == 1 and not results[0]["ok"]
    assert "JSONDecodeError" in results[0]["error"]
