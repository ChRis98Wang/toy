"""Strict warm starts transfer policy features across training revisions."""

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from qyro_t1.registry import KD, TASK
from t1.learner import Learner
from t1.task import TROT_CLEARANCE, Task
from tools import strict_timed


def test_transfer_only_shared_networks_and_require_matching_contract():
    task = Task("cpu", toys=0, reward_profile=TROT_CLEARANCE)
    source, target = Learner(task, "cpu"), Learner(task, "cpu")
    source.configure_toy_risk("expected")
    target.configure_toy_risk("expected")
    source.models["toy_risk"].positives.fill_(100)
    legs = SimpleNamespace(settings=TASK, kd=KD)
    state = source.state_dict()
    ck = dict(task=TASK, hidden=1024, wheel_kd=KD, learner=state)
    critic_before = target.critic.net[0].weight.detach().clone()
    assert strict_timed.init_from(target, legs, ck)
    for key in ("policy", "wm", "fpm"):
        torch.testing.assert_close(target.models[key].state_dict(), source.models[key].state_dict())
    torch.testing.assert_close(target.critic.net[0].weight, critic_before)
    assert target.models["toy_risk"].positives.item() == 0
    assert all(not opt.state for opt in target.optimizers.values())

    old = dict(state)
    old.pop("wheel_wm_version")
    old["wm"] = {"net.0.weight": torch.zeros(1)}
    with torch.no_grad():
        target.wm.net[0].weight.zero_()
        target.policy.net[0].weight.zero_()
    assert not strict_timed.init_from(target, legs, {**ck, "learner": old})
    assert not target.wm.net[0].weight.any()
    torch.testing.assert_close(target.policy.state_dict(), source.policy.state_dict())

    for bad in (
        dict(learner=dict(state, wheel_wm_version=-1)),
        dict(learner=dict(state, action_contract="direct_joint_v1")),
        dict(task=dict(TASK, gait="cat")), dict(task=dict(TASK, lift=.1)),
        dict(wheel_kd=KD + .1), dict(hidden=128),
        dict(learner=dict(state, policy={**state["policy"], "extra_norm.mean": torch.zeros(116)})),
        dict(learner=dict(state, policy={**state["policy"], "obs_norm.mean": torch.zeros(54)})),
    ):
        with pytest.raises(ValueError, match="--init-from"):
            strict_timed.init_from(target, legs, {**ck, **bad})


def test_init_from_excludes_resume_and_checks_domain(monkeypatch, tmp_path):
    args = ["strict_timed", "--out", str(tmp_path), "--seconds", "1", "--init-from", "other.pt"]
    monkeypatch.setattr(sys, "argv", [*args, "--resume", "old.pt"])
    with pytest.raises(SystemExit) as exc:
        strict_timed.main()
    assert exc.value.code == 2
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(strict_timed, "load", lambda _: {"domain": {"profile": "pilot", "version": 1}})
    with pytest.raises(ValueError, match="DR profile"):
        strict_timed.main()


def test_optional_checkpoint_resolves_from_launch_directory(tmp_path):
    root = tmp_path / "repo"
    script = root / "tools" / "risk_timed.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(Path(strict_timed.__file__).with_name(script.name), script)
    fake = root / ".venv" / "bin" / "python"
    fake.parent.mkdir(parents=True)
    fake.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
    fake.chmod(0o755)
    (root / "assets").mkdir()
    (root / "assets" / "t1.xml").write_text("<mujoco/>")
    path = tmp_path / "previous run.pt"
    cmd = ["bash", str(script), "120", "expected", path.name]
    assert subprocess.run(cmd, cwd=tmp_path).returncode == 2
    assert not (root / "runs").exists()
    path.write_bytes(b"test")
    result = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, check=True)
    assert result.stdout.splitlines()[-2:] == ["--init-from", str(path.resolve())]
