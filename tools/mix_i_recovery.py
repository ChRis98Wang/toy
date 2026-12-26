"""Validate and archive a pinned Mix I run before the trainer resumes in place."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

if not __package__:  # python tools/mix_i_batch.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from student.forget_me_not.t1.distill import _training_lock, save


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _align_log(trial, step):
    """Reject gaps in committed history. Preserve even torn bytes past the checkpoint."""
    path = trial / "train/metrics.jsonl"
    with path.open("rb") as stream:
        for i in range(1, step + 1):
            row = stream.readline()
            if not row.endswith(b"\n") or json.loads(row).get("iteration") != i:
                raise ValueError(f"Missing or invalid iteration {i} in {path}")
        end = stream.tell()
        if end == os.fstat(stream.fileno()).st_size:
            return
        with tempfile.NamedTemporaryFile(dir=trial, prefix=f"metrics-after-{step}-",
                                         suffix=".jsonl", delete=False) as archive:
            shutil.copyfileobj(stream, archive)
            archive.flush()
            os.fsync(archive.fileno())
        print(f"Archived uncommitted metrics at {archive.name}", flush=True)
        # The training lock is held. Never truncate until the tail is durable.
        with path.open("r+b") as log:
            log.truncate(end)


def _archive(trial, step, expected):
    """Publish only complete backups, never replace a previous handoff."""
    dst = trial / f"resume-{step}"
    if dst.exists():
        if (_digest(dst / "latest.pt") != expected or not (dst / "metrics.jsonl").is_file()
                or _digest(dst / "frozen_teacher.pt") != _digest(trial / "teacher.pt")):
            raise ValueError(f"Inconsistent archived state at {dst}")
        return
    with tempfile.TemporaryDirectory(dir=trial, prefix=".snapshot-") as tmp:
        folder = Path(tmp) / "state"
        folder.mkdir()
        for name in ("latest.pt", "metrics.jsonl", "frozen_teacher.pt"):
            shutil.copy2(trial / "train" / name, folder / name)
        if _digest(folder / "latest.pt") != expected:
            raise ValueError(f"Checkpoint changed while archiving {trial}")
        folder.rename(dst)
    print(f"Archived full training state at {dst}", flush=True)


def prepare_checkpoint(trial, info, through, previous, expected, *, audit=False):
    """Only resume the original objective, resources, control budget and clock."""
    import torch

    train = trial / "train"
    last = train / "latest.pt"
    with _training_lock(train):
        ck = torch.load(last, weights_only=True, map_location="cpu")
        step, cfg = ck["iteration"], ck["config"]
        terms = info.get("impact_terms") or []
        if (type(step) is not int or not (previous or 1) <= step <= through
                or cfg["initial_student"]["sha256"] != info["source"]
                or cfg.get("impact_terms", []) != terms
                or (terms and cfg.get("impact_revision") != "per_leg_v1")
                or cfg["ppo_reward"] != "impact_v3"):
            raise ValueError(f"Unexpected checkpoint at {last}")
        if audit and step != through:
            raise ValueError("audit requires a completed pilot checkpoint")
        if (ck.get("mix_g") != dict(version="mix_i_v1", seed=31517, layout_iters=25,
                                    until=50000, iteration=step)
                or not {"optimizer", "student", "auxiliary"} <= ck.keys()
                or cfg.get("teacher_sha256") != info["teacher"] or cfg.get("robot_sha256") != info["robot"]
                or _digest(train / "frozen_teacher.pt") != info["teacher"]):
            raise ValueError(f"Changed schedule, resources or incomplete resume state at {last}")
        if step == through:
            # The trainer saves latest first. A crash between its two atomic writes
            # must not silently evaluate the previous student or export optimizer state.
            export = train / "student.pt"
            if export.exists():
                iteration = torch.load(export, weights_only=True, map_location="cpu")["iteration"]
                if iteration == through:
                    return step
                if iteration > through:
                    raise ValueError(f"Student ahead of checkpoint at {train}")
                with tempfile.NamedTemporaryFile(dir=trial, prefix="previous-student-", suffix=".pt",
                                                 delete=False) as old:
                    with export.open("rb") as src:
                        shutil.copyfileobj(src, old)
            fields = ("format", "profile", "frequency", "iteration", "config", "student", "mix_g")
            save(export, {k: ck[k] for k in fields})
            print(f"Restored student export at {export} from {last}", flush=True)
            return step
        if step == previous and _digest(last) != expected:
            raise ValueError(f"Checkpoint changed after the last evaluation: {last}")
        if previous and step > previous:
            backup = trial / f"resume-{previous}" / "latest.pt"
            if backup.exists() and _digest(backup) != expected:
                raise ValueError(f"Changed handoff checkpoint at {backup}")
            if not backup.exists():
                print(f"{trial.name}: legacy run, no backup of iteration {previous}", file=sys.stderr)
        _align_log(trial, step)
        if step == previous:
            _archive(trial, step, expected)
        return step
