"""Verify V2 provenance, the student layout contract and frozen planning on CPU."""
from pathlib import Path

import pytest
import torch

from .distill_teacher import load_teacher, require_v2_5000
from .test_k_six import study as study


def v2_checkpoint(ck):
    """Adapt a synthetic K teacher to the metadata emitted by 32178b3."""
    ck.update(iteration=5000, init_iteration=24361, backend="isaaclab", lab_task="trot-waypoint-c-dr")
    ck["task"]["toys"] = 96
    ck["record"].update(teacher_v2=True, toy_shapes="mixed-v2", contact_cone="elliptic",
                        toys=96, iteration=5000, init_iteration=24361)
    ck["learner"]["physics_mode"] = "timed"
    return ck


def test_v2_loaded_metadata(study):
    path = Path(study[0][1])
    previous = load_teacher(path)
    with pytest.raises(ValueError, match="V2"):
        require_v2_5000(previous)
    ck = v2_checkpoint(torch.load(path, weights_only=True))
    torch.save(ck, path)
    teacher = load_teacher(path)
    require_v2_5000(teacher)
    assert teacher.teacher_v2 and teacher.init_iteration == 24361 and teacher.iteration == 5000
    assert teacher.contact_cone == "elliptic" and teacher.toys == 96
    assert (teacher.trained_toy_shapes, teacher.toy_shapes) == ("mixed-v2", "rich")
    assert not any(p.requires_grad for net in (teacher.policy, teacher.fpm) for p in net.parameters())
    assert not previous.teacher_v2 and previous.toy_shapes == previous.trained_toy_shapes == "rich"


def test_v2_bad_provenance(study):
    path = Path(study[0][1])
    ck = v2_checkpoint(torch.load(path, weights_only=True))
    for section, key, value in ((ck, "init_iteration", 9999), (ck, "backend", "mjlab"),
                                (ck, "lab_task", "cat-waypoint-c-dr"),
                                (ck["record"], "teacher_v2", False), (ck["record"], "iteration", 4900),
                                (ck["record"], "teacher_v2", "true"), (ck["record"], "adaptive_speed", False),
                                (ck["learner"], "physics_mode", "baseline")):
        old = section[key]
        section[key] = value
        torch.save(ck, path)
        with pytest.raises(ValueError):
            require_v2_5000(load_teacher(path))
        section[key] = old
    ck["record"]["iteration"] = ck["iteration"] = 4999
    torch.save(ck, path)
    with pytest.raises(ValueError, match="V2"):
        require_v2_5000(load_teacher(path))
