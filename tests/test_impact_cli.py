"""Opt-in hard-hit features and migration of the C-DR teacher."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tools import strict_timed as cli
from tools.waypoint_trial import LAB_TROT_TASK


def parse(monkeypatch, out, *flags, checkpoint=None, task=LAB_TROT_TASK):
    monkeypatch.setattr(sys, "argv", ["strict_timed", "--device", "cpu", "--seconds", "10",
                                      "--out", str(out), "--lab-task", task, *flags])
    monkeypatch.setattr(cli, "load", lambda _: checkpoint)
    seen = []
    monkeypatch.setattr(cli, "train", lambda args, *_: seen.append(args))
    cli.main()
    return seen[0]


def test_gap_remains_default_and_closing_is_opt_in(monkeypatch, tmp_path):
    default = parse(monkeypatch, tmp_path / "default")
    assert (default.hard_hit_model, default.hard_hit_weight) == ("gap", 0.)
    transfer = parse(monkeypatch, tmp_path / "transfer", "--init-from", "teacher.pt",
                     "--hard-hit-model", "closing", "--hard-hit-weight", "1")
    assert (transfer.hard_hit_model, transfer.hard_hit_weight) == ("closing", 1.)
    assert (transfer.risk_feedback, transfer.fpm_bootstrap, transfer.precision_weight) == ("on", 0, .25)
    assert transfer.teacher_speed_cap == 1. and transfer.adaptive_speed


@pytest.mark.parametrize("task, flags", [
    (LAB_TROT_TASK, ("--hard-hit-model", "other")),
    (LAB_TROT_TASK, ("--hard-hit-model", "closing")),
    (LAB_TROT_TASK, ("--hard-hit-model", "closing", "--hard-hit-weight", "1", "--risk-feedback", "shadow")),
    (cli.LAB_TASK, ("--hard-hit-model", "closing", "--hard-hit-weight", "1")),
])
def test_invalid_model_fails_before_training(monkeypatch, tmp_path, task, flags):
    with pytest.raises(SystemExit) as exc:
        parse(monkeypatch, tmp_path, *flags, task=task)
    assert exc.value.code == 2 and not (tmp_path / "progress.json").exists()


@pytest.mark.parametrize("saved, expected, other", [(None, "gap", "closing"), ("closing", "closing", "gap")])
def test_resume_inherits_model_and_rejects_changes(monkeypatch, tmp_path, capsys, saved, expected, other):
    record = dict(event_weight=3.75, risk_feedback="on", hard_hit_weight=1.)
    if saved:
        record["hard_hit_model"] = saved
    ck = dict(iteration=50, record=record)
    resume = parse(monkeypatch, tmp_path / "ok", "--resume", "teacher.pt", checkpoint=ck)
    assert resume.hard_hit_model == expected and resume.hard_hit_weight == 1.
    with pytest.raises(SystemExit):
        parse(monkeypatch, tmp_path / "changed", "--resume", "teacher.pt",
              "--hard-hit-model", other, checkpoint=ck)
    assert "saved --hard-hit-model" in capsys.readouterr().err


@pytest.mark.skipif(not (Path(__file__).parents[1] / "assets/t1.xml").is_file(),
                    reason="requires a locally supplied T1 MJCF")
@pytest.mark.parametrize("source, target", [("gap", "closing"), ("closing", "gap"), ("closing", "closing")])
def test_transfer_reuses_only_compatible_hard_heads(source, target):
    from t1.gait import gait_settings
    from t1.learner import Learner
    from t1.task import Task

    settings = gait_settings("trot-precision", teacher_speed=1.)
    legs = SimpleNamespace(kd=.5, settings=settings)

    def build(kind):
        task = Task(toys=0, dr_profile="deploy", waypoint_mode="fan", **settings)
        task.hard_hit_model, task.hard_hit_weight = kind, 1.
        return Learner(task, "cpu", hidden=1024, physics_mode="timed")

    previous, new = build(source), build(target)
    previous._add_contact_risk().positives.fill_(123)
    with torch.no_grad():
        next(previous._add_hard_risk().parameters()).fill_(.625)
    cold = {k: v.clone() for k, v in new._add_hard_risk().state_dict().items()}
    record = {} if source == "gap" else dict(hard_hit_model=source)
    ck = dict(learner=previous.state_dict(), task=settings, hidden=1024, wheel_kd=.5, record=record)
    assert cli.init_from(new, legs, ck, transfer_c=True)
    for key in ("policy", "wm", "fpm", "critic", "contact_risk"):
        torch.testing.assert_close(new.models[key].state_dict(), ck["learner"][key], atol=0., rtol=0.)
    expected = ck["learner"]["hard_risk"] if source == target else cold
    torch.testing.assert_close(new.models["hard_risk"].state_dict(), expected, atol=0., rtol=0.)
    assert not any(opt.state for opt in new.optimizers.values())
