"""All Colab calls in these tests are simulated locally."""

import os
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

from tools import colab


def test_training_xml_is_an_explicit_single_file_exception(tmp_path, monkeypatch):
    monkeypatch.setattr(colab, "ROOT", tmp_path)
    colab.git("init", "-q")
    (tmp_path / ".gitignore").write_text("/assets/\n/robot_source/\n/runs/\n")
    (tmp_path / "README.md").write_text("test")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/mesh.STL").write_bytes(b"private")
    xml = tmp_path / "assets/t1.xml"
    xml.write_bytes(b"<mujoco/>")
    paths = ["assets/t1.xml", "README.md"]
    assert colab.pack(tmp_path / "normal.tgz") == ["README.md"]
    assert colab.pack(tmp_path / "opt-in.tgz", include_mjcf=True) == paths
    xml.unlink()
    xml.symlink_to(tmp_path / "README.md")
    with pytest.raises(colab.WorkflowError):
        colab.pack(tmp_path / "link.tgz", include_mjcf=True)


def test_pack_worktree_and_head(tmp_path, monkeypatch):
    monkeypatch.setattr(colab, "ROOT", tmp_path)
    colab.git("init", "-q")
    (tmp_path / "t1").mkdir()
    (tmp_path / "tools").mkdir()
    for path in ("t1/b.py", "t1/a.py", "tools/setup.sh", "tools/keys.pem", "t1/.env", "token", "tools/x.pt"):
        (tmp_path / path).write_text(path)
    (tmp_path / "tools/setup.sh").chmod(0o755)
    (tmp_path / "t1/link").symlink_to(tmp_path / "token")
    colab.git("add", ".")
    colab.git("-c", "user.name=Test", "-c", "user.email=test@localhost", "commit", "-qm", "test")
    head, tree = tmp_path / "head.tgz", tmp_path / "tree.tgz"
    assert colab.pack(head, True) == ["t1/a.py", "t1/b.py", "tools/setup.sh"]
    colab.pack(tree)
    assert tree.read_bytes() == head.read_bytes()
    (tmp_path / "t1/a.py").unlink()
    (tmp_path / "t1/local.py").write_text("worktree")
    assert colab.pack(tree) == ["t1/b.py", "t1/local.py", "tools/setup.sh"]
    with tarfile.open(tree) as f:
        assert f.getmember("tools/setup.sh").mode == 0o755
        assert f.extractfile("t1/local.py").read() == b"worktree"
    assert not colab.included("tools/../../token")


def test_pull_validates_both_files_before_replacing(tmp_path, monkeypatch):
    monkeypatch.setattr(colab, "ROOT", tmp_path)
    remote = tmp_path / "source"
    local = tmp_path / "runs"
    local.mkdir()
    remote.mkdir()
    prev = local / "latest.pt"
    prev.write_bytes(b"before")
    old_sha = colab.fingerprint(prev)[1]
    for name in ["latest.pt", "metrics.jsonl"]:
        (remote / name).write_bytes(b"after")
    monkeypatch.setattr(colab, "artifact_metadata", lambda path: colab.fingerprint(remote / Path(path).name))

    def download(command, path, target):
        assert command == "download"
        assert path.startswith("/content/t1-runs/")
        shutil.copyfile(remote / Path(path).name, target)
        if broken and path.endswith(".jsonl"):
            Path(target).write_bytes(b"truncated")

    broken = True
    monkeypatch.setattr(colab, "cli", download)
    with pytest.raises(colab.WorkflowError, match="did not match"):
        colab.pull(True)
    assert prev.read_bytes() == b"before"
    broken = False
    colab.pull(True)
    assert prev.read_bytes() == b"after"
    assert (local / f"latest-{old_sha}.pt").read_bytes() == b"before"
    assert (local / "metrics.jsonl").read_bytes() == b"after"
    monkeypatch.setattr(colab, "cli", lambda *args: pytest.fail("redundant download"))
    colab.pull(True)


@pytest.mark.parametrize("fail, expected, ok", [
    ("", "pack start push setup resume pull stop", True),
    ("missing-xml", "pack", False),
    ("start", "pack start", False),
    ("setup", "pack start push setup stop", False),
    ("pull", "pack start push setup resume pull pull", False),
])
def test_wrapper_release(tmp_path, fail, expected, ok):
    # No real Colab executable or Python interpreter is used in the script.
    (tmp_path / "tools").mkdir()
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs/latest.pt").write_bytes(b"stub")
    shutil.copyfile(colab.ROOT / "tools/t4.sh", tmp_path / "tools/t4.sh")
    stub = tmp_path / "python3"
    stub.write_text(
        '#!/bin/bash\necho "$2" >> trace\n'
        'if [[ "$2" == pack || "$2" == push ]]; then\n'
        '  [[ "$3" == --include-mjcf ]] || exit 1\n'
        '  [[ "$FAIL" == missing-xml ]] || echo assets/t1.xml\n'
        'fi\n[[ "$2" != "$FAIL" ]]\n'
    )
    stub.chmod(0o755)
    (tmp_path / "colab").symlink_to(stub)
    result = subprocess.run(["bash", "tools/t4.sh", "--resume", "--include-mjcf"], cwd=tmp_path,
                            env=dict(os.environ, PATH=f"{tmp_path}:/usr/bin:/bin", FAIL=fail))
    assert (result.returncode == 0) == ok
    assert (tmp_path / "trace").read_text().split() == expected.split()
