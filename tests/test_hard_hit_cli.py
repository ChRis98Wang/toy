"""Lab C-DR hard-hit settings, checkpoint compatibility and optional head transfer."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tools import strict_timed as cli
from tools.waypoint_trial import LAB_C_TASK


def arguments(monkeypatch, out, *flags, checkpoint=None):
    monkeypatch.setattr(sys, "argv", ["strict_timed", "--device", "cpu", "--seconds", "10",
                                      "--out", str(out), *flags])
    monkeypatch.setattr(cli, "load", lambda _: checkpoint)
    seen = []
    monkeypatch.setattr(cli, "train", lambda args, *_: seen.append(args))
    cli.main()
    return seen[0]


def test_hard_hit_is_opt_in_and_independent_of_deadline_and_contact_cost(monkeypatch, tmp_path):
    flags = ("--lab-task", LAB_C_TASK)
    fresh = arguments(monkeypatch, tmp_path / "fresh", *flags)
    assert fresh.hard_hit_weight == fresh.deadline_weight == 0.
    transfer = arguments(monkeypatch, tmp_path / "transfer", *flags, "--init-from", "C.pt",
                         "--hard-hit-weight", "1.25", "--deadline-weight", "3")
    assert (transfer.hard_hit_weight, transfer.deadline_weight) == (1.25, 3.)
    assert (transfer.event_weight, transfer.risk_feedback, transfer.fpm_bootstrap) == (3.75, "on", 0)


@pytest.mark.parametrize("task, weight", [(LAB_C_TASK, "-1"), (LAB_C_TASK, "inf"),
                                          (LAB_C_TASK, "nan"), (cli.LAB_TASK, "2"), (None, "2")])
def test_invalid_hard_hit_settings_stop_before_training(monkeypatch, tmp_path, capsys, task, weight):
    flags = ("--lab-task", task) if task else ()
    with pytest.raises(SystemExit) as exc:
        arguments(monkeypatch, tmp_path, *flags, "--hard-hit-weight", weight)
    assert exc.value.code == 2 and "--hard-hit-weight" in capsys.readouterr().err
    assert not (tmp_path / "progress.json").exists()


def test_hard_hit_resume_inherits_and_rejects_changed_weight(monkeypatch, tmp_path, capsys):
    flags = ("--lab-task", LAB_C_TASK, "--resume", "same-version.pt")
    ck = dict(iteration=10, record=dict(event_weight=3.75, risk_feedback="on", deadline_weight=3.))
    old = arguments(monkeypatch, tmp_path / "old", *flags, checkpoint=ck)
    assert old.hard_hit_weight == 0.
    ck["record"]["hard_hit_weight"] = 1.25
    resume = arguments(monkeypatch, tmp_path / "resume", *flags, checkpoint=ck)
    assert (resume.hard_hit_weight, resume.deadline_weight) == (1.25, 3.)
    with pytest.raises(SystemExit):
        arguments(monkeypatch, tmp_path / "changed", *flags, "--hard-hit-weight", "0", checkpoint=ck)
    assert "saved --hard-hit-weight" in capsys.readouterr().err


@pytest.mark.skipif(not (Path(__file__).parents[1] / "assets/t1.xml").is_file(),
                    reason="requires a locally supplied T1 MJCF")
def test_transfer_c_preserves_five_networks_and_only_imports_requested_hard_head():
    from t1.gait import gait_settings
    from t1.learner import Learner
    from t1.task import Task

    settings = gait_settings("cat-smooth")
    legs = SimpleNamespace(kd=.5, settings=settings)

    def build(weight):
        task = Task(toys=0, dr_profile="deploy", waypoint_mode="fan", **settings)
        task.hard_hit_weight = weight
        return Learner(task, "cpu", hidden=1024, physics_mode="timed")

    previous = build(0.)
    previous._add_contact_risk().positives.fill_(123)
    ck = dict(learner=previous.state_dict(), task=settings, hidden=1024, wheel_kd=.5)
    assert "hard_risk" not in ck["learner"]
    new = build(1.25)
    assert cli.init_from(new, legs, ck, transfer_c=True)
    for key in ("policy", "wm", "fpm", "critic", "contact_risk"):
        torch.testing.assert_close(new.models[key].state_dict(), ck["learner"][key], atol=0., rtol=0.)
    assert "hard_risk" in new.models
    with torch.no_grad():
        next(new.models["hard_risk"].parameters()).fill_(.625)
    ck["learner"] = new.state_dict()
    imported = build(2.)
    assert cli.init_from(imported, legs, ck, transfer_c=True)
    torch.testing.assert_close(imported.models["hard_risk"].state_dict(), ck["learner"]["hard_risk"],
                               atol=0., rtol=0.)
    assert not any(opt.state for opt in imported.optimizers.values())
    assert cli.init_from(previous, legs, ck, transfer_c=True)
    assert "hard_risk" not in previous.models and "hard_risk" not in previous.optimizers
