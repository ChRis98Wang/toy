"""CPU contract for the pre-PPO paired, immutable, no-update evaluation."""
import json
from argparse import Namespace

import pytest

from .distill_holdout import LANES, LAYOUTS, LEVELS, qualify


@pytest.fixture
def run(tmp_path):
    # Deliberately conflicting training defaults. The probe must explicitly
    # pin all of them, leaving args unchanged for the subsequent PPO run.
    args = Namespace(out=tmp_path, ppo_from=tmp_path / "student.pt", seed=999000, until=5000, layout_iters=25,
                     toy_shapes="rich", finish_lead_m=.15, fan_fov_deg=112, robot_mesh_dir=tmp_path / "mesh",
                     num_envs=2048, contact_cone="pyramidal", progressive_dr=True, progressive_timeout=True,
                     start_mode="mixed", full_share=.75, vision_seed_mode="legacy", ablate_risk=True,
                     ablate_candidate=True, ablate_plan=True, foot_read="off", teacher=[tmp_path / "live.pt"])
    teacher = Namespace(sha256="b" * 64)
    ck = dict(sha256="a" * 64, iteration=3000, config=dict(seed=991000, layout_iters=25))
    return args, ck, teacher


def _scores(n, student):
    scores = dict(episodes=n, goals=n, gentle_goals=n, faults=0, events_per_episode=.3, mean_peak_n=18.)
    if student:
        scores.update(landing_expected_count=n * 10, landing_observed_count=n * 10,
                      landing_observed_error_cm=1.8, landing_unsafe_count=n // 2)
    return scores


def _evaluate(trial):
    student = not trial.eval_teacher
    rows = [dict(seed=trial.seed + i, start_mode=trial.start_mode, **_scores(trial.num_envs, student))
            for i in range(trial.layouts)]
    entry = dict(gait="trot-precision", frequency=3.2, teacher_speed=1., adaptive_speed=True,
                 sha256=("a" if student else "b") * 64, layouts=rows,
                 summary=_scores(trial.num_envs * trial.layouts, student))
    return dict(mode="student" if student else "teacher", dr="deploy", contact_cone=trial.contact_cone,
                physics_full_probability=trial.full_share, num_envs=trial.num_envs,
                episode_seconds=18, start_mode=trial.start_mode, toys=trial.toys,
                toy_shapes=trial.toy_shapes, finish_lead_m=trial.finish_lead_m, fan_fov_deg=trial.fan_fov_deg,
                eval_full_dr=trial.eval_full_dr, vision_heavy_probability=1., vision_dr=trial.vision_dr,
                vision_seed_mode=trial.vision_seed_mode, ablate_candidate=trial.ablate_candidate,
                ablate_risk=trial.ablate_risk, ablate_plan=trial.ablate_plan, results=[entry])


@pytest.mark.parametrize("prior_seed", [991000, 1000000])
def test_paired_frozen_holdout_has_disjoint_seeds_and_snapshot_provenance(run, prior_seed):
    args, ck, teacher = run
    ck["config"]["seed"] = prior_seed
    source = vars(args).copy()
    calls = []

    def evaluate(trial):
        assert trial.out.is_dir() and trial.eval and trial.eval_full_dr
        assert not trial.progressive_dr and not trial.progressive_timeout
        assert trial.foot_read is None and trial.preset is None
        if trial.eval_teacher:
            assert not trial.sync_read and trial.robot_mesh_dir is None
            assert not trial.eval_student and trial.teacher == [args.out / "frozen_teacher.pt"]
        else:
            assert trial.sync_read and trial.robot_mesh_dir == args.robot_mesh_dir
            assert not trial.teacher and trial.eval_student == args.ppo_from
        calls.append((trial.toys, trial.seed, trial.eval_teacher))
        return _evaluate(trial)

    result = qualify(*run, evaluate)
    assert vars(args) == source
    seed = result["start_seed"]
    assert seed > max(prior_seed + ck["iteration"] // ck["config"]["layout_iters"],
                      args.seed + args.until // args.layout_iters)
    assert calls == [(toys, seed + i * LAYOUTS, teacher_control)
                     for i, toys in enumerate(LEVELS) for teacher_control in (False, True)]
    assert result["passed"] and all(level["passed"] for level in result["levels"])
    assert result["student_sha256"] == ck["sha256"] and result["teacher_sha256"] == teacher.sha256
    assert result["student_iteration"] == ck["iteration"]
    assert result == json.loads((args.out / "holdout/qualification.json").read_text())


@pytest.mark.parametrize("teacher_control, field, value", [
    (True, "contact_cone", "pyramidal"), (False, "start_mode", "mixed"), (True, "episode_seconds", 22),
    (False, "ablate_risk", True), (False, "ablate_candidate", True), (False, "ablate_plan", True),
    (True, "physics_full_probability", .75), (False, "vision_heavy_probability", .7),
    (False, "vision_seed_mode", "legacy"), (True, "fan_fov_deg", 60), (False, "toy_shapes", "classic"),
    (False, "depth_probe", "blank"), (True, "eval_full_dr", False), (False, "finish_lead_m", 0.),
])
def test_mismatched_probe_protocol_fails_closed(run, teacher_control, field, value):
    def evaluate(trial):
        summary = _evaluate(trial)
        if trial.eval_teacher == teacher_control:
            summary[field] = value
        return summary

    with pytest.raises(ValueError, match="configuration"):
        qualify(*run, evaluate)


@pytest.mark.parametrize("teacher_control", [False, True])
@pytest.mark.parametrize("change", ["sha", "short", "duplicate", "total", "gait"])
def test_mismatched_probe_records_fail_closed(run, teacher_control, change):
    def evaluate(trial):
        summary = _evaluate(trial)
        entry = summary["results"][0]
        if trial.eval_teacher == teacher_control:
            if change == "sha":
                entry["sha256"] = "c" * 64
            elif change == "short":
                entry["layouts"][0]["episodes"] = LANES - 1
            elif change == "duplicate":
                entry["layouts"][1]["seed"] = entry["layouts"][0]["seed"]
            elif change == "total":
                entry["summary"]["episodes"] -= 1
            elif change == "gait":
                entry["frequency"] = 2.56
        return summary

    with pytest.raises(ValueError, match="checkpoint|gait"):
        qualify(*run, evaluate)


@pytest.mark.parametrize("updates", [
    {"goals": 0, "gentle_goals": 0}, {"events_per_episode": 20.}, {"mean_peak_n": 240.},
    {"landing_observed_error_cm": 2.501}, {"landing_expected_count": 5000},
    {"landing_unsafe_count": 600}, {"landing_observed_count": None}, {"faults": 1},
])
def test_a_single_failed_dense_level_revokes_qualification(run, updates):
    def evaluate(trial):
        summary = _evaluate(trial)
        if not trial.eval_teacher and trial.toys == 64:
            summary["results"][0]["summary"].update(updates)
        return summary

    with pytest.raises(ValueError, match="64-toy"):
        qualify(*run, evaluate)
    report = json.loads((run[0].out / "holdout/qualification.json").read_text())
    assert not report["passed"] and not report["levels"][-1]["passed"]
    assert report["levels"][-1]["toys"] == 64
    assert all(row["passed"] for row in report["levels"][:-1])


@pytest.mark.parametrize("teacher_control, field, value", [
    (False, "landing_observed_count", 0), (False, "landing_expected_count", 0),
    (False, "landing_observed_count", None), (False, "landing_expected_count", None),
    (True, "faults", 1), (False, "faults", 1),
    (True, "start_mode", "mixed"), (False, "start_mode", "approach"),
])
def test_pooled_metrics_cannot_hide_a_broken_layout(run, teacher_control, field, value):
    def evaluate(trial):
        summary = _evaluate(trial)
        if trial.eval_teacher == teacher_control:
            row = summary["results"][0]["layouts"][-1]
            if value is None:
                del row[field]
            else:
                row[field] = value
        return summary

    with pytest.raises(ValueError):
        qualify(*run, evaluate)
