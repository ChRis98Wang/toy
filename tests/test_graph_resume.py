"""Resume the pre-fix graph version without accepting other source changes."""

import hashlib
import subprocess

import pytest

from tools import graph_resume as migration


def test_lab_scene_migration_matches_only_the_verified_runner_pair():
    from tools.strict_timed import digest

    ck = dict(backend="isaaclab", lab_task="cat-waypoint-risk", continue_on_contact=True,
              runner="5ba2daee8e958f1be195324876abda573cc755945941b3bfe60debc72c04d690")
    # The exception was for 3bfdeaa -> 87b4b88. It must not silently
    # cover a new training recipe or a different learner.
    current = "442f6220ae8e2686268d2457465803f28d1be423c7a61b31829fa2d56015203f"
    assert migration.lab_scene_resume(ck, current)
    assert not migration.lab_scene_resume(ck, digest(True))
    for k, v in dict(backend="mjlab", lab_task=None, continue_on_contact=False, runner="different").items():
        assert not migration.lab_scene_resume({**ck, k: v}, current)
    assert not migration.lab_scene_resume(ck, "different")


def test_resume_only_previous_graph_patch(tmp_path, monkeypatch):
    (tmp_path / "assets").mkdir()
    (tmp_path / "t1").mkdir()
    xml = tmp_path / "assets/t1.xml"
    xml.write_bytes(b"robot")
    graph = tmp_path / "t1/actor_graph.py"
    graph.write_bytes(b"new")
    (tmp_path / "t1/task.py").write_bytes(b"same")
    monkeypatch.setattr(migration, "__file__", str(tmp_path / "tools/graph_resume.py"))
    patch = hashlib.sha256(b"t1/actor_graph.py\0newt1/task.py\0same").hexdigest()
    monkeypatch.setattr(migration, "_PATCH", patch)
    source = hashlib.sha256(b"assets/t1.xml\0robott1/actor_graph.py\0oldt1/task.py\0same")
    old_runner, runner = next(iter(migration._RUNNERS.items()))
    ck = dict(runner=old_runner, source=source.hexdigest())

    def read_blob(command, **kwargs):
        assert command[-1] == migration._PARENT + ":t1/actor_graph.py"
        return b"old"

    monkeypatch.setattr(subprocess, "check_output", read_blob)
    assert migration.graph_resume(ck, runner)
    assert not migration.graph_resume(dict(ck, runner="unrelated"), runner)
    assert not migration.graph_resume(dict(ck, source="unrelated"), runner)
    assert not migration.graph_resume(ck, "unrelated")
    graph.write_bytes(b"modified")
    assert not migration.graph_resume(ck, runner)
    graph.write_bytes(b"new")
    xml.write_bytes(b"different")
    assert not migration.graph_resume(ck, runner)

    def missing_object(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "check_output", missing_object)
    with pytest.raises(ValueError, match=migration._PARENT):
        migration.graph_resume(ck, runner)


def test_old_cone_checkpoint_requires_matching_pyramidal_source(tmp_path, monkeypatch):
    (tmp_path / "assets").mkdir()
    (tmp_path / "t1").mkdir()
    (tmp_path / "assets/t1.xml").write_bytes(b"robot")
    (tmp_path / "t1/sim.py").write_bytes(b"new")
    monkeypatch.setattr(migration, "__file__", str(tmp_path / "tools/graph_resume.py"))
    monkeypatch.setattr(migration, "_CONE_PATCH", hashlib.sha256(b"t1/sim.py\0new").hexdigest())
    old, current = next(iter(migration._CONE_RUNNERS.items()))
    ck = dict(runner=old, source=hashlib.sha256(b"assets/t1.xml\0robott1/sim.py\0old").hexdigest())
    monkeypatch.setattr(subprocess, "check_output", lambda cmd, **kw: b"old")
    assert migration.graph_resume(ck, current)
    assert not migration.graph_resume(dict(ck, record=dict(contact_cone="elliptic")), current)
    assert not migration.graph_resume(dict(ck, source="unrelated"), current)
