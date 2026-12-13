"""Exercise the time schedule and both snapshot destinations entirely offline."""

import json
import shutil

import pytest

from tools import long_job
from tools.drive_backup import mirror
from tools.timed_train import Publisher, course


def test_curriculum():
    assert [course(t, 36000)[1] for t in [0, 1800, 7200, 14400, 30600, 35400]] == [
        0,
        32,
        64,
        112,
        32,
        112,
    ]
    assert all(course(t, 36000)[2] not in (101, 102, 103) for t in range(0, 36000, 100))
    compile(long_job.remote_code(1800, "0" * 64), "remote", "exec")


def test_transfer(tmp_path, monkeypatch):
    source, drive, local = (tmp_path / s for s in ("vm", "drive", "local"))
    for path in (source, drive, local):
        path.mkdir()
    (drive / "checkpoints").mkdir()
    pub = Publisher(source, 40)
    status = {}

    def fetch(path, target, *args):
        shutil.copyfile(source / path.split("/")[-1], target)

    monkeypatch.setattr(long_job, "download", fetch)
    for it in (41, 42):
        record = {"iteration": it, "stage": "flat", "toys": 0}
        with (source / "metrics.jsonl").open("a") as out:
            out.write(json.dumps(record) + "\n")
        (source / "latest.pt").write_bytes(str(it).encode())
        pub.publish(record, final=it == 42)
        if it == 42:
            part = source / "part-0001.zip"
            original = part.read_bytes()
            part.write_bytes(b"bad")
            with pytest.raises(ValueError):
                long_job.sync(local)
            with pytest.raises(ValueError):
                mirror(source, drive, status)
            for dst in (drive, local):
                assert (dst / "latest.pt").read_bytes() == b"41"
            part.write_bytes(original)
        assert mirror(source, drive, status) == long_job.sync(local)
        assert mirror(source, drive, status) == long_job.sync(local)
        assert status["through"] == it
    for dst in (drive, local):
        for f in ("latest.pt", "metrics.jsonl"):
            assert (dst / f).read_bytes() == (source / f).read_bytes()
