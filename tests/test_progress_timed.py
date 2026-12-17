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
