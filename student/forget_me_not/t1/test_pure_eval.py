"""Evaluation must select exactly one controller before loading any weights."""
import sys
from types import SimpleNamespace

import pytest
import torch

from . import distill


STUDENT = ["--toy-root", ".", "--eval-student", "student.pt", "--device", "cpu"]


@pytest.mark.parametrize("flags", [
    ["--teacher", "teacher.pt"], ["--eval-teacher"], ["--teacher-selection", "selection.json"],
    ["--teacher-iteration", "100"], ["--teacher-sha256", "x"], ["--teacher-only-iters", "1"],
    ["--anneal-iters", "500"], ["--demo-fraction", ".1"], ["--ppo-from", "student.pt"],
])
def test_student_cli_rejects_mixed_authority(flags):
    with pytest.raises(SystemExit):
        distill.options(STUDENT + flags)


@pytest.mark.parametrize("change", [
    dict(teacher=["teacher.pt"]), dict(eval_teacher=True, teacher=["teacher.pt"]),
    dict(eval_student=None), dict(demo_fraction=.25),
])
def test_direct_eval_rejects_conflicts_before_loading(change, monkeypatch):
    args = distill.options(STUDENT)
    vars(args).update(change)
    monkeypatch.setattr(distill, "read_student", lambda _: pytest.fail("loaded a checkpoint"))
    monkeypatch.setitem(sys.modules, __package__ + ".distill_teacher", None)
    with pytest.raises(ValueError, match="checkpoint"):
        distill.evaluate(args)


def test_wrong_checkpoint_never_falls_back_to_teacher(tmp_path, monkeypatch):
    path = tmp_path / "teacher.pt"
    torch.save({"format": "teacher", "iteration": 100}, path)
    args = distill.options(STUDENT)
    args.eval_student = path
    monkeypatch.setitem(sys.modules, __package__ + ".distill_teacher", None)
    monkeypatch.setitem(sys.modules, __package__ + ".distill_env", SimpleNamespace(
        scene=lambda *_: pytest.fail("constructed a scene for an invalid student")))
    with pytest.raises(ValueError, match="joint student checkpoint"):
        distill.evaluate(args)


def test_teacher_eval_remains_a_separate_reference(tmp_path, monkeypatch):
    args = distill.options(["--toy-root", ".", "--eval-teacher", "--teacher", "teacher.pt",
                            "--layouts", "1", "--out", str(tmp_path), "--device", "cpu"])
    teacher = SimpleNamespace(settings={"gait": "trot-precision", "speed": 1.}, iteration=42,
                              adaptive_speed=True, frequency=3.2, toy_shapes="rich", toys=80, sha256="teacher")

    class TeacherTrial:
        def __init__(self, env, expert, student, *a, **kw):
            assert expert is teacher and student is None

        def evaluate(self):
            return torch.zeros(12)

    env = SimpleNamespace(begin_rollout=lambda _: None, fault_stats=dict)
    monkeypatch.setitem(sys.modules, __package__ + ".distill_teacher", SimpleNamespace(load_teacher=lambda _: teacher))
    monkeypatch.setitem(sys.modules, __package__ + ".distill_env", SimpleNamespace(scene=lambda *_: env))
    monkeypatch.setattr(__package__ + ".distill_rollout.Stream", TeacherTrial)
    monkeypatch.setattr(distill, "_close", lambda _: None)
    monkeypatch.setattr(distill, "read_student", lambda _: pytest.fail("loaded a student"))
    result = distill.evaluate(args)
    assert result["mode"] == "teacher" and "student_only" not in result
    assert "control_audit" not in result["results"][0]["layouts"][0]
