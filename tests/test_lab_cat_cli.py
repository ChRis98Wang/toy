"""Check the Cat preset without the private T1 XML, Lab, mjlab or a GPU."""

import sys
from types import SimpleNamespace

import pytest

from tools import strict_timed as cli


def arguments(monkeypatch, tmp_path, *flags):
    monkeypatch.setattr(sys, "argv", ["strict_timed", "--device", "cpu", "--seconds", "10",
                                      "--out", str(tmp_path), *flags])
    seen = []
    monkeypatch.setattr(cli, "train", lambda args, *_: seen.append(args))
    cli.main()
    return seen[0]


def test_lab_cat_defaults(monkeypatch, tmp_path):
    args = arguments(monkeypatch, tmp_path, "--lab-task", "cat-waypoint-risk", "--max-iters", "12")
    assert args.backend == "isaaclab" and args.continue_on_contact
    assert (args.gait, args.contact_course, args.reward_profile) == ("cat-smooth", "progressive", "stable-progress")
    assert (args.risk_feedback, args.event_weight, args.limit_n) == ("on", 2.5, 0.5)
    assert (args.physics_wm, args.dr_profile, args.waypoint_mode) == ("timed", "deploy", "fan")
    assert args.max_iters == 12 and not args.lab_graph


@pytest.mark.parametrize("mode", ["baseline", "pd", "conditioned", "timed"])
def test_same_course_across_wm_and_shadow(monkeypatch, tmp_path, mode):
    args = arguments(monkeypatch, tmp_path, "--backend", "isaaclab", "--physics-wm", mode,
                     "--event-weight", "3.75", "--risk-feedback", "shadow")
    assert args.lab_task == cli.LAB_TASK and args.physics_wm == mode and args.dr_profile == "deploy"
    assert args.risk_feedback == "shadow" and args.event_weight == 3.75


def test_existing_mjlab_defaults(monkeypatch, tmp_path):
    args = arguments(monkeypatch, tmp_path)
    assert args.backend == "mjlab" and args.physics_wm == "baseline" and not args.lab_graph
    assert args.dr_profile == "off" and args.waypoint_mode == "straight"


@pytest.mark.parametrize("flags", [
    ["--backend", "mjlab"], ["--dr-profile", "off"], ["--gait", "trot"],
    ["--contact-course", "classic"], ["--reward-profile", "legacy"],
    ["--lab-graph"], ["--extend-from", "old.pt"], ["--max-iters", "0"],
])
def test_bad_lab_settings_fail_before_sim(monkeypatch, tmp_path, flags):
    with pytest.raises(SystemExit) as exc:
        arguments(monkeypatch, tmp_path, "--lab-task", cli.LAB_TASK, *flags)
    assert exc.value.code == 2
    assert not (tmp_path / "progress.json").exists()


def test_lab_resume_guards():
    args = SimpleNamespace(backend="isaaclab", physics_wm="timed")
    ck = {"backend": "isaaclab", "learner": {"action_contract": "world_ik_v1", "physics_mode": "timed"}}
    cli.validate_resume(ck, args, "world_ik_v1")
    with pytest.raises(ValueError, match="backends"):
        cli.validate_resume({**ck, "backend": "mjlab"}, args, "world_ik_v1")
    with pytest.raises(ValueError, match="contract"):
        cli.validate_resume(ck, args, "direct_joint_v1")
    del ck["learner"]["physics_mode"]
    with pytest.raises(ValueError, match="physics-wm"):
        cli.validate_resume(ck, args, "world_ik_v1")


def test_rebuild_is_opt_in_and_smoke_only(monkeypatch, tmp_path):
    flags = ("--lab-task", cli.LAB_TASK, "--lab-rebuild-check", "--wm-only-iters", "1",
             "--fpm-bootstrap", "6", "--max-iters", "20")
    assert arguments(monkeypatch, tmp_path / "smoke", *flags).lab_rebuild_check
    with pytest.raises(SystemExit):
        arguments(monkeypatch, tmp_path, *flags, "--resume", "latest.pt")
    with pytest.raises(SystemExit):
        arguments(monkeypatch, tmp_path, *flags[:-2])


def test_mjlab_actor_transfer_must_retrain_new_wm():
    ck = {"learner": {}}  # First-generation WM has no physics_mode key.
    quick = cli.Warmup(wm_only_iters=1)
    cli.validate_warm_start(ck, "baseline", quick)
    cli.validate_warm_start(ck, "timed", cli.Warmup())
    with pytest.raises(ValueError, match="300 WM warm-up"):
        cli.validate_warm_start(ck, "timed", quick)


def test_init_cannot_relabel_a_different_conditioning_layout():
    ck = {"learner": {"physics_mode": "timed", "physics_dim": 181, "physics_version": 1}}
    with pytest.raises(ValueError, match="incompatible physics WM"):
        cli.validate_warm_start(ck, "timed", cli.Warmup())


def test_c_lab_settings_and_transfer(monkeypatch, tmp_path):
    flags = ("--lab-task", "cat-waypoint-c-dr")
    args = arguments(monkeypatch, tmp_path / "fresh", *flags)
    assert (args.backend, args.lab_task, args.gait, args.contact_course) == (
        "isaaclab", "cat-waypoint-c-dr", "cat-smooth", "progressive")
    assert (args.physics_wm, args.dr_profile, args.waypoint_mode) == ("timed", "deploy", "fan")
    assert (args.risk_feedback, args.event_weight, args.limit_n) == ("on", 3.75, .5)
    assert cli.Warmup.resolve(args, None) == cli.Warmup()
    transfer = arguments(monkeypatch, tmp_path / "transfer", *flags, "--init-from", "C.pt")
    assert cli.Warmup.resolve(transfer, None) == cli.Warmup(fpm_bootstrap=0)
    ck = dict(backend="isaaclab", lab_task="cat-waypoint-risk",
              learner=dict(physics_mode="timed", action_contract="world_ik_v1"))
    with pytest.raises(ValueError, match="lab-task"):
        cli.validate_resume(ck, args, "world_ik_v1")
    cli.validate_resume(dict(ck, lab_task=args.lab_task), args, "world_ik_v1")


@pytest.mark.parametrize("conflict", [
    ("--event-weight", "2.5"), ("--risk-feedback", "shadow"), ("--limit-n", "2"),
    ("--dr-profile", "pilot"), ("--waypoint-mode", "straight"), ("--physics-wm", "baseline"),
    ("--init-from", "C.pt", "--fpm-bootstrap", "6"),
])
def test_c_preset_conflict(monkeypatch, tmp_path, conflict):
    with pytest.raises(SystemExit):
        arguments(monkeypatch, tmp_path, "--lab-task", "cat-waypoint-c-dr", *conflict)
    assert not (tmp_path / "progress.json").exists()
