"""Launcher contract tests, no robot or private policy required."""

import csv
import hashlib
import json
from types import SimpleNamespace

import pytest

from tools import eval_teacher, teacher_v2


def test_freeze_source_when_latest_checkpoint_is_overwritten(tmp_path):
    source = tmp_path / "latest.pt"
    source.write_bytes(b"24361")
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    frozen = teacher_v2.freeze(source, tmp_path, sha)
    source.write_bytes(b"24362")
    assert frozen.read_bytes() == b"24361"
    other = tmp_path / "race"
    other.mkdir()
    with pytest.raises(RuntimeError, match="changed"):
        teacher_v2.freeze(source, other, sha)


@pytest.mark.parametrize("mismatch", [None, "phase", "gait", "dr_full", "teacher_v2", "collider"])
def test_compare_commands_and_matching(tmp_path, monkeypatch, mismatch):
    def generate(cmd, *, check):
        assert check and cmd[2] == "tools.eval_teacher"
        a = eval_teacher.options(cmd[3:])
        assert a.full_share == 1 and a.dr_profile == "deploy" and a.backend == "lab"
        transfer = a.out.name == "transfer"
        assert a.checkpoint == (args.candidate if transfer else args.checkpoint)
        row = dict(toys=96, seed=a.seed, lane=0, dr_full=True, teacher_v2=a.teacher_v2,
                   phase=.5, first_waypoint_xy_yaw=[2, 0, .1], friction=.5, start_x_m=0.,
                   cmd_delay_ms=12, feedback_delay_ms=20, gait="trot-precision", lab_task=teacher_v2.LAB_TROT_TASK,
                   execution="native", iteration=5000 if transfer else 24361)
        summary = dict(episodes=1, truncated=0, goal_rate=1., gentle_goal_rate=float(transfer),
                       clean_goal_rate=0., events_per_episode=1., mean_peak_n=50. if transfer else 61.,
                       falls=0, outside=0, faults=0, wheel_assembly_hard_rate=float(not transfer),
                       goal_mean_net_mps=.3, field_target_error_cm=2.)
        if transfer and mismatch:
            if mismatch == "collider":
                del summary["wheel_assembly_hard_rate"]
            else:
                row[mismatch] = False
        a.out.mkdir(parents=True)
        (a.out / "episodes.jsonl").write_text(json.dumps(row))
        (a.out / "evaluation.json").write_text(json.dumps(dict(sha256=a.checkpoint.name, contact_cone="elliptic",
                toy_shapes=a.toy_shapes, results=[dict(toys=96, summary=summary)])))
    monkeypatch.setattr(teacher_v2.subprocess, "run", generate)
    args = SimpleNamespace(checkpoint=tmp_path / "v1", candidate=tmp_path / "v2", seed=1050,
                           levels=[96], layouts=1, lanes=1, out=tmp_path)
    args.checkpoint.touch()
    args.candidate.touch()
    source = dict(sha256="v1", iteration=24361, contact_cone="elliptic")
    info = dict(original=source, planner=source, transfer=dict(source, sha256="v2", iteration=5000))
    if mismatch:
        with pytest.raises(RuntimeError):
            teacher_v2.compare(args, info)
        assert not (tmp_path / "paired.csv").exists()
        return
    teacher_v2.compare(args, info)
    with (tmp_path / "paired.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 9 and rows[-1]["suite"] == "unseen"
    assert (tmp_path / "paired.html").read_text().count("+100.00") == 3
