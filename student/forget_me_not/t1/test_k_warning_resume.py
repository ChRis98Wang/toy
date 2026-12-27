"""Exercise the early-warning objective through K's real CPU checkpoint path."""
import json
import math

import pytest
import torch

from . import distill, lead_warning
from .test_mix_i import JointRollout, _joint_fixture


@pytest.fixture
def warning_run(tmp_path, monkeypatch):
    teacher = _joint_fixture(monkeypatch, tmp_path)
    collect = JointRollout.collect

    def collect_with_warning(self, *args):
        state, batch, scores = collect(self, *args)
        # All three lanes have a full 6-tick window starting at tick 3,
        # including the lane that reset after tick 2. Only RL hits a toy.
        peaks = batch["leg_toy_peak_n"]
        peaks[7, :, 2] = 75.
        batch["issued_lead80"] = torch.zeros_like(peaks)
        batch["issued_lead80"][3, :, 2] = .9
        return state, batch, scores

    monkeypatch.setattr(JointRollout, "collect", collect_with_warning)
    out = tmp_path / "lead"
    out.mkdir()
    latest = out / "latest.pt"
    base = ["--toy-root", str(tmp_path), "--device", "cpu", "--no-tensorboard",
            "--profile", "small", "--num-envs", "3", "--batch-envs", "2"]

    def run(*flags, fresh=False):
        if fresh:
            mode = ["--teacher", str(teacher), "--fresh-k", "lead", "--out", str(out),
                    "--until", "251", "--stop-after", "1"]
        else:
            mode = ["--preset", distill.SYNC_PRESET, "--fast-distill", "--resume", str(latest)]
        distill.train(distill.options([*base, *mode, *flags]), tmp_path)
        row = json.loads((out / "metrics.jsonl").read_text().splitlines()[-1])
        return torch.load(latest, weights_only=True), row

    return run, latest


def _check_warning(row):
    assert row["early_warning"] == lead_warning.VERSION
    assert row["lead80_weight"] == lead_warning.WEIGHT
    assert 0. < row["lead80_loss"] < math.inf
    assert row["lead80_samples"] > 0
    # Only one lane is deterministic both before and after the PPO hand-off.
    assert row["lead80_tp"] == row["lead80_rl_tp"] == 1
    assert row["lead80_fp"] == 0
    assert row["student_updates"] > 0


def test_upgrade_and_inherit_early_warning(warning_run):
    run, latest = warning_run
    old, row = run(fresh=True)
    assert "early_warning" not in old["config"] and "lead80_loss" not in row
    # Advance just the synthetic clocks to exercise both the last warm-up
    # update and the first PPO update without running 249 CPU iterations.
    old["iteration"] = old["mix_g"]["iteration"] = 249
    old["steps_collected"] = 249 * old["config"]["num_envs"] * old["config"]["steps"]
    torch.save(old, latest)
    with pytest.raises(ValueError, match="training configuration changed"):
        run("--early-warning", "--lr", "0.0003", "--stop-after", "250")

    upgraded, row = run("--early-warning", "--stop-after", "250")
    _check_warning(row)
    assert row["iteration"] == 250 and row["ppo_samples"] == 0
    assert upgraded["config"] == dict(old["config"], early_warning=lead_warning.VERSION)
    assert upgraded["student"].keys() == old["student"].keys()
    assert max(s["step"] for s in upgraded["optimizer"]["state"].values()) == 2

    resumed, row = run()
    _check_warning(row)
    assert row["iteration"] == 251 and row["ppo_samples"] == 9
    assert resumed["config"] == upgraded["config"]


def test_fresh_warning_rejects_unknown_version(warning_run):
    run, latest = warning_run
    saved, row = run("--early-warning", fresh=True)
    _check_warning(row)
    assert saved["config"]["early_warning"] == lead_warning.VERSION
    saved["config"]["early_warning"] = "unknown"
    torch.save(saved, latest)
    with pytest.raises(ValueError, match="Unsupported early warning"):
        run("--early-warning", "--stop-after", "25")
