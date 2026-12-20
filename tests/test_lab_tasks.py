from types import SimpleNamespace

import pytest
import torch

from qyro_t1 import lab_tasks


def options(name, **overrides):
    args = dict(backend=None, lab_task=name, toy_risk=None, continue_on_contact=False,
                contact_course=None, dr_profile=None, waypoint_mode=None)
    cfg = SimpleNamespace(**(args | overrides))
    lab_tasks.configure(cfg)
    return cfg


def test_two_lab_tasks():
    cat, trot = options("cat-progressive"), options("trot-risk")
    assert cat.continue_on_contact and cat.contact_course == "progressive" and cat.toy_risk == "off"
    assert not trot.continue_on_contact and not trot.contact_course and trot.toy_risk == "expected"
    assert (cat.gait, trot.gait) == ("cat-smooth", "trot")
    for cfg in (cat, trot):
        assert (cfg.backend, cfg.waypoint_mode, cfg.dr_profile) == ("isaaclab", "fan", "deploy")
    legacy = options(None)
    assert (legacy.backend, legacy.waypoint_mode, legacy.dr_profile) == ("mjlab", "straight", "off")
    assert legacy.gait == "trot" and legacy.toy_risk == "off"


@pytest.mark.parametrize("name,conflict", [
    ("cat-progressive", {"backend": "mjlab"}),
    ("cat-progressive", {"toy_risk": "expected"}),
    ("cat-progressive", {"contact_course": "classic"}),
    ("trot-risk", {"continue_on_contact": True}),
    ("trot-risk", {"toy_risk": "off"}),
])
def test_reject_conflicts(name, conflict):
    with pytest.raises(ValueError):
        options(name, **conflict)


def test_cat_checkpoint_is_not_a_trot_checkpoint(tmp_path):
    from t1.train import load, source_hash, ACTION_CONTRACT

    path = tmp_path / "test.pt"
    ck = dict(format="qyro_t1_tgi_v1", source=source_hash(), task=dict(gait="cat-smooth"),
              learner=dict(gait="cat-smooth", action_contract=ACTION_CONTRACT))
    torch.save(ck, path)
    assert load(path, expected_gait="cat-smooth") == ck
    with pytest.raises(ValueError):
        load(path, expected_gait="trot")
    ck["learner"]["gait"] = "trot"
    torch.save(ck, path)
    with pytest.raises(ValueError):
        load(path, expected_gait="cat-smooth")
