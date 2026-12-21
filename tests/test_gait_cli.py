"""Strict simulation and playback must use the gait that produced the actor."""

import json
import sys

import numpy as np
import pytest

from qyro_t1.registry import KD, TASK, resolve_gait
from t1.gait import gait_key, gait_settings
from t1.task import Task
from tools import sim_play, strict, strict_timed


def test_registered_gait_compatibility():
    old = dict(task=TASK, wheel_kd=KD)
    cat = dict(task=gait_settings("cat"), wheel_kd=KD)
    assert "gait" not in TASK and TASK["frequency"] == 1.65
    assert resolve_gait(None, []) == resolve_gait(None, [old]) == "trot"
    assert resolve_gait("cat", []) == resolve_gait(None, [cat, cat]) == "cat"
    for request, checkpoints in (
        ("cat", [old]), ("trot", [cat]), (None, [old, cat]),
        (None, [dict(cat, task=dict(cat["task"], duty=0.5))]),
        (None, [dict(cat, wheel_kd=0.0)]),
    ):
        with pytest.raises(ValueError, match="gait"):
            resolve_gait(request, checkpoints)


def test_fresh_strict_and_continuing_cat_commands_use_precision():
    for continuing in (False, True):
        for name in (None, "cat", "cat-smooth"):
            assert resolve_gait(name, [], continuing=continuing, training=True) == "cat-smooth"
        ck = dict(task=gait_settings("cat"), wheel_kd=KD)
        assert resolve_gait(None, [ck], continuing=continuing, training=True) == "cat"
    assert resolve_gait("trot", [], training=True) == "trot"


def test_contact_course_defaults_to_dense_cat_but_preserves_checkpoint_gaits():
    assert resolve_gait(None, [], continuing=True) == "cat-smooth"
    for name in ("cat", "cat-smooth", "trot"):
        ck = dict(task=gait_settings(name), wheel_kd=KD)
        assert resolve_gait(name, [], continuing=True) == name
        assert resolve_gait(None, [ck], continuing=True) == name
    with pytest.raises(ValueError, match="gait"):
        resolve_gait("cat-smooth", [dict(task=gait_settings("cat"), wheel_kd=KD)], continuing=True)


def test_play_infers_gait_and_only_reference_can_override(monkeypatch):
    ck = dict(task=dict(seed=42, toys=16, **gait_settings("cat")))
    monkeypatch.setattr(sim_play, "load", lambda _: ck)
    args = ["--checkpoint", "cat.pt", "--training-scene"]
    _, cfg = sim_play.configuration(sim_play.options(args))
    assert cfg == ck["task"]
    with pytest.raises(SystemExit, match="gait"):
        sim_play.configuration(sim_play.options([*args, "--gait", "trot"]))
    _, cfg = sim_play.configuration(sim_play.options([*args, "--reference", "--gait", "trot"]))
    assert gait_key(cfg) == gait_key(TASK)
    assert cfg["seed"] == 42 and ck["task"]["gait"] == "cat"


def test_strict_eval_infers_cat_for_all_lanes(monkeypatch, tmp_path):
    settings = gait_settings("cat")
    task = Task("cpu", toys=0, **settings)
    agent = strict.Learner(task, "cpu", hidden=8)
    ck = dict(task=settings, wheel_kd=KD, learner=agent.state_dict(), iteration=1, hidden=8)
    monkeypatch.setattr(strict, "load", lambda _: ck)
    output = tmp_path / "cat.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "strict", "eval", "--checkpoint", "cat.pt", "--toys", "0", "--steps", "14",
        "--seeds", "101", "--output", str(output),
    ])
    strict.main()
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 4 and all(row["gait"] == "cat" for row in rows)
    report = json.loads((tmp_path / "cat-summary.json").read_text())
    assert report["gait"] == "cat"
    for row in rows:
        with np.load(tmp_path / "cat-traces" / row["trace_file"]) as z:
            assert z["gait"] == "cat"
            swing = ~z["clock_stance"].astype(bool)
            loaded = z["contact_after"].astype(bool)
            assert np.bincount(loaded.sum(1), minlength=5).tolist() == row["support_steps"]
            assert int(swing.sum()) == row["swing_samples"] > 0
            assert int((swing & ~loaded).sum()) == row["swing_unloaded"]
    for group in report["groups"]:
        assert 0 <= group["three_plus_rate"] <= 1
        assert 0 <= group["swing_unloaded_rate"] <= 1


@pytest.mark.parametrize("module, mode", [(strict, ["train"]), (strict_timed, ["--seconds", "1"])])
def test_resume_rejects_gait_switch_before_simulation(module, mode, monkeypatch, tmp_path):
    ck = dict(task=TASK, wheel_kd=KD, iteration=1, record={"reward_profile": strict.DEFAULT_REWARD})
    monkeypatch.setattr(module, "load", lambda _: ck)
    monkeypatch.setattr(sys, "argv", [
        "strict", *mode, "--device", "cpu", "--resume", "trot.pt",
        "--gait", "cat", "--out", str(tmp_path),
    ])
    with pytest.raises(ValueError, match="gait"):
        module.main()
