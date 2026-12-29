"""CLI, deployment ablations and count-weighted landing reports without Lab."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from . import distill, distill_play


ROOT = ["--toy-root", "."]
STUDENT = [*ROOT, "--eval-student", "student.pt"]
PLAY = [*ROOT, "--checkpoint", "student.pt"]


def test_start_mode_defaults_and_evaluation_only_controls():
    train = [*ROOT, "--fresh-mix", "--teacher", "teacher.pt"]
    assert distill.options(train).start_mode is None
    assert distill.options(STUDENT).start_mode == "standard"
    assert distill.options([*ROOT, "--eval-teacher", "--teacher", "teacher.pt"]).start_mode == "standard"
    assert distill_play.options(PLAY).start_mode == "standard"
    for mode in ("mixed", "standard", "approach"):
        assert distill.options([*train, "--start-mode", mode]).start_mode == mode
        assert distill.options([*STUDENT, "--start-mode", mode]).start_mode == mode
    for flag in (["--ablate-candidate"], ["--foot-read", "grid"]):
        with pytest.raises(SystemExit):
            distill.options([*train, *flag])
        with pytest.raises(SystemExit):
            distill.options([*ROOT, "--eval-teacher", "--teacher", "teacher.pt", *flag])


def test_play_spatial_overrides_and_old_checkpoint_guards():
    cfg = dict(config=dict(start_mode="mixed", seed=12, toys=8))
    args = distill_play.configuration(distill_play.options(
        [*PLAY, "--start-mode", "approach", "--foot-read", "grid", "--ablate-candidate"]), cfg)
    assert args.start_mode == "approach"
    assert args.front_square is False
    assert distill_play.configuration(distill_play.options([*PLAY, "--front-square"]), cfg).front_square
    cfg["config"]["front_square"] = True
    assert distill_play.configuration(distill_play.options(PLAY), cfg).front_square
    assert not distill_play.configuration(distill_play.options([*PLAY, "--no-front-square"]), cfg).front_square
    model = SimpleNamespace(foot_memory=SimpleNamespace(local_read=True, read_mode="all"),
                            candidates=SimpleNamespace(ablate=False))
    distill._apply_spatial_options(model, args)
    assert not model.foot_memory.local_read and model.foot_memory.read_mode == "grid"
    assert model.candidates.ablate
    old = SimpleNamespace(foot_memory=SimpleNamespace(read_mode="all", local_read=False))
    for flag in (["--ablate-candidate"], ["--foot-read", "grid"]):
        with pytest.raises(ValueError, match="adaptive v2"):
            distill._apply_spatial_options(old, distill.options([*STUDENT, *flag]))
    for mode in ("latest", "off", "all"):
        distill._apply_spatial_options(old, distill.options([*STUDENT, "--foot-read", mode]))
        assert old.foot_memory.read_mode == mode


def test_evaluation_records_landing_counts_and_respects_ablations(monkeypatch, tmp_path):
    cli = [*STUDENT, "--device", "cpu", "--toys", "16", "--layouts", "3", "--out", str(tmp_path),
           "--start-mode", "approach", "--ablate-candidate", "--foot-read", "grid"]
    args = distill.options(cli)
    model = torch.nn.Module()
    model.lo, model.hi = torch.zeros(12), torch.ones(12)
    model.foot_memory = SimpleNamespace(local_read=True, read_mode="all")
    model.candidates = SimpleNamespace(ablate=False)
    model.plan_action = None
    ck = dict(config=dict(start_mode="mixed", adaptive_distill="adaptive_v2"), sha256="fixture",
              iteration=3, frequency=3.2)
    monkeypatch.setattr(distill, "read_student", lambda _: (model, ck))
    monkeypatch.setattr(distill, "_close", lambda env: None)

    def scene(config, seed, toys, teacher):
        assert config.start_mode == "approach" and teacher is None
        assert model.candidates.ablate and not model.foot_memory.local_read
        return SimpleNamespace(legs=model, begin_rollout=lambda _: None, fault_stats=dict)

    class Stream:
        def __init__(self, env, teacher, policy, seed, *a, **kw):
            assert teacher is None and policy is model
            self.student_only = False
            i = seed - args.seed
            self.landing = [dict(landing_observed_count=1, landing_observed_error_cm=2.),
                            dict(landing_observed_count=0),
                            dict(landing_observed_count=3, landing_observed_error_cm=6.)][i]

        def require_student_only(self):
            self.student_only = True

        def evaluate(self):
            assert self.student_only
            self.ticks = 1
            return torch.ones(1)

        def control_audit(self):
            return {"ticks": self.ticks}

    def report(total):
        return dict(episodes=int(total.item()), faults=0, goals=1, gentle_goals=1, clean_goals=0,
                    events_per_episode=1., mean_peak_n=20.)

    monkeypatch.setitem(sys.modules, __package__ + ".distill_env", SimpleNamespace(scene=scene))
    monkeypatch.setitem(sys.modules, __package__ + ".distill_rollout", SimpleNamespace(Stream=Stream, report=report))
    result = distill.evaluate(args)
    assert result == json.loads((tmp_path / "evaluation.json").read_text())
    assert result["ablate_candidate"] and result["foot_read"] == "grid"
    assert result["student_only"] and result["landing_reference"] == "metrics_only"
    assert result["policy_mode"] == "override"
    assert result["policy_overrides"] == {"ablate_candidate": True, "foot_read": "grid"}
    assert result["start_mode"] == "approach"
    entry = result["results"][0]
    assert [r["landing_observed_count"] for r in entry["layouts"]] == [1, 0, 3]
    assert all(r["control_audit"] == {"ticks": 1} for r in entry["layouts"])
    assert entry["summary"]["landing_observed_count"] == 4
    assert entry["summary"]["landing_observed_error_cm"] == 5.
    assert distill._landing_summary([entry["layouts"][1]]) == {"landing_observed_count": 0}
    assert distill._landing_summary([{}, {}]) == {}


def test_random_play_layout_is_reproducible_by_seed(monkeypatch):
    import secrets
    monkeypatch.setattr(secrets, "randbelow", lambda n: 881)
    cfg = dict(config=dict(seed=12, toys=80))
    play = distill_play.configuration(distill_play.options([*PLAY, "--front-square", "--random-layout"]), cfg)
    assert play.front_square and play.seed == 881 and play.toys == 80
    assert distill.options([*STUDENT, "--front-square"]).front_square
    with pytest.raises(SystemExit):
        distill_play.options([*PLAY, "--random-layout", "--seed", "12"])
