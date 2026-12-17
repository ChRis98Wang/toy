"""Launch the new strict schedule without touching a GPU or an existing run."""

import shutil
import subprocess
import sys
from pathlib import Path

from tools import strict_timed


def test_new_run_defaults_to_progressive_and_resume_uses_checkpoint(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(strict_timed, "train", lambda args, *_: seen.append(args.strict_course))
    monkeypatch.setattr(strict_timed, "load", lambda _: {"iteration": 1})
    for i, extra in enumerate([[], ["--strict-course", "classic"], ["--resume", "run.pt"]]):
        monkeypatch.setattr(sys, "argv", [
            "strict_timed", "--seconds", "1", "--out", str(tmp_path / str(i)), *extra,
        ])
        strict_timed.main()
    assert seen == ["progressive", "classic", None]


def test_launcher_validates_budget_and_uses_fresh_output_directory(tmp_path):
    script = tmp_path / "tools" / "progress_timed.sh"
    script.parent.mkdir()
    shutil.copyfile(Path(strict_timed.__file__).with_name(script.name), script)
    fake = tmp_path / ".venv" / "bin" / "python"
    fake.parent.mkdir(parents=True)
    fake.write_text('#!/usr/bin/env bash\necho "$@"\n')
    fake.chmod(0o755)
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "t1.xml").write_text("<mujoco/>")

    def run(*args, **env):
        return subprocess.run(["bash", str(script), *args], env={"PATH": "/bin:/usr/bin", **env},
                              capture_output=True, text=True)

    for bad in (run(), run("0"), run("86401"), run("99", NUM_ENVS="0"), run("7", STRICT_COURSE="oops")):
        assert bad.returncode == 2
    assert not (tmp_path / "runs").exists()
    first = run("123")
    assert first.returncode == 0
    assert "--gait trot --reward-profile trot-clearance --strict-course progressive" in first.stdout
    assert "--device cuda:0 --num-envs 512 --rollout 40 --seconds 123 --budget 123" in first.stdout
    again = run("123")
    assert again.returncode == 0 and first.stdout != again.stdout
    control = run("3", DEVICE="cpu", NUM_ENVS="4", STRICT_COURSE="classic")
    assert control.returncode == 0
    assert "--strict-course classic" in control.stdout and "--device cpu --num-envs 4" in control.stdout


def test_progress_resume_keeps_training_phases_and_excludes_warmup(monkeypatch, tmp_path):
    """Exercise three real updates through the strict runner, with in-memory checkpoints."""
    from types import SimpleNamespace

    class SmallBatch(strict_timed.Learner):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.wm_batch = 8
            self.policy_batch = 2

    saved = {}
    monkeypatch.setattr(strict_timed, "Learner", SmallBatch)
    monkeypatch.setattr(strict_timed, "save", lambda _, state: saved.update(state))
    # End each timed segment after exactly one update without a wall-time race.
    monkeypatch.setattr(strict_timed, "time", SimpleNamespace(monotonic=lambda: 0.))
    pub = SimpleNamespace(publish=lambda *_: None)
    args = SimpleNamespace(
        device="cpu", gait="trot", dr_profile="off", limit_n=.5, num_envs=2,
        rollout=40, strict_course="progressive", success_episodes=None,
        reward_profile="trot-clearance", init_from=None, out=tmp_path,
        budget=86400, sync_seconds=300,
    )
    for i, phase in enumerate(("model_warmup", "fixed_scan", "learned_scan"), 1):
        if i == 1:
            args.wm_only_iters, args.fpm_bootstrap = 1, 2
            args.warmup_wm_batches, args.warmup_fpm_steps = 1, 1
        elif i == 2:
            del args.wm_only_iters, args.fpm_bootstrap, args.warmup_wm_batches, args.warmup_fpm_steps
        strict_timed.train(args, pub, saved or None, deadline=.5)
        row = saved["record"]
        assert row["iteration"] == i and row["policy_iteration"] == i - 1
        assert row["training_phase"] == phase and row["fpm_active"] == (i == 3)
        assert row["actor_input_dim"] == 396 and row["wheel_wm_version"] == 1
        assert row["bptt_steps"] == (0 if i == 1 else 32)
        if i == 1:
            assert row["strict_decision"] == "warmup" and row["actor_lr"] == 0
            assert saved["strict_course"]["completed"] == 0
            assert row["steps"] == args.num_envs * 104
        else:
            assert row["strict_decision"] == "collect" and row["strict_demote_guard"]
            assert row["steps"] == args.num_envs * 40
