"""Synthetic files only. Do not import the simulator or load a checkpoint."""
import csv
import json

import pytest

from tools import impact_report as report


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _trial(root, group, through=300):
    folder = root / group
    _write(folder / "manifest.json", dict(source="origin", teacher="teacher", robot="robot", ref="ref",
                                          impact_terms=report.IMPACT_ARMS[group]))
    _write(folder / f"report-{through}.json", dict(health=dict(through=through), student=group,
                                                  checkpoint="different", verdict="pass" if group == "C0" else "review"))
    for toys in report.LEVELS:
        better = group != "C0"
        layouts = [dict(seed=seed, episodes=128, faults=0, events_per_episode=4 - better,
                        mean_peak_n=200 - (10 if better and i < 2 else 0))
                   for i, seed in enumerate(report.SEEDS)]
        summary = dict(episodes=384, faults=0, goals=288 + 12 * better, gentle_goals=0, clean_goals=0,
                       falls=12, events_per_episode=4 - better, mean_peak_n=200 - 20 * better / 3,
                       first_forward_mps=.4, events_per_net_m=2 - .5 * better,
                       landing_observed_error_cm=3 - better, swing_hit_leg_tick_rate=.01,
                       wheel_hard_episodes=24, candidate_touchdown_error_cm=None,
                       candidate_safe_available_rate=.7, candidate_supported_safe_rate=.3 + .1 * better,
                       candidate_selected_rate=.5, candidate_safe_selected_rate=.6,
                       arrival_events_only_rate=.1, arrival_peak_only_rate=.2, arrival_both_rate=.7)
        if better:
            summary["candidate_touchdown_error_cm"] = 1.
        data = dict(toys=toys, start_mode="standard", mode="student", dr="deploy", vision_dr="v25",
                    eval_full_dr=True, mix_i_dr=True, num_envs=128, physics_full_probability=1.,
                    vision_heavy_probability=1., results=[dict(sha256=group, iteration=through,
                                                              layouts=layouts, summary=summary)])
        _write(folder / f"eval-{through}-{toys}/evaluation.json", data)


def test_pair_with_control_and_leave_missing_values_blank(tmp_path, capsys):
    for group in report.IMPACT_ARMS:
        _trial(tmp_path, group)
    path = tmp_path / "table.csv"
    report.main(["--out", str(tmp_path), "--csv", str(path)])
    output = capsys.readouterr().out
    assert "78.12(+3.12)" in output and "2/3" in output and "—" in output
    with path.open(newline="") as src:
        rows = list(csv.DictReader(src))
    assert len(rows) == 16
    base, other = rows[:2]
    assert base["group"] == "C0" and base["paired_wins"] == ""
    assert other["group"] == "P" and other["verdict"] == "review"
    assert other["paired_wins"] == "2" and float(other["delta_goal_rate"]) == 12 / 384
    assert float(other["delta_events_per_net_m"]) == -.5
    assert float(other["wheel_hard_rate"]) == 24 / 384 and float(other["gentle_goal_rate"]) == 0.
    assert other["swing_hard_rate"] == "" and other["delta_swing_hard_rate"] == ""
    assert base["candidate_touchdown_error_cm"] == "" and other["delta_candidate_touchdown_error_cm"] == ""
    assert float(other["candidate_touchdown_error_cm"]) == 1.
    assert float(other["delta_candidate_supported_safe_rate"]) == pytest.approx(.1)
    assert float(other["candidate_safe_available_rate"]) == .7 and float(other["candidate_selected_rate"]) == .5
    assert [float(other[key]) for key in ("arrival_events_only_rate", "arrival_peak_only_rate",
                                         "arrival_both_rate")] == [.1, .2, .7]


def test_subsets_and_handoff_iteration(tmp_path):
    for group in ("C0", "W"):
        _trial(tmp_path, group, 1800)
    rows = report.collect(tmp_path, 1800, ["W"])
    assert [r["group"] for r in rows] == ["C0", "W"] * 4
    assert all(r["through"] == 1800 for r in rows)
    with pytest.raises(ValueError, match="groups"):
        report.collect(tmp_path, 1800, ["W", "W"])


@pytest.mark.parametrize("key", ["source", "ref", "teacher", "robot", "impact_terms"])
def test_mismatched_manifest(tmp_path, key):
    for group in ("C0", "S"):
        _trial(tmp_path, group)
    manifest = tmp_path / "S/manifest.json"
    _write(manifest, {**json.loads(manifest.read_text()), key: "wrong"})
    with pytest.raises(ValueError, match=key):
        report.collect(tmp_path, groups=["S"])


@pytest.mark.parametrize("key", ["seed", "episodes", "faults", "sha256", "iteration", "toys", "mix_i_dr",
                                  "vision_geometry", "swing_hit_leg_tick_rate"])
def test_stale_or_unpaired_evaluation(tmp_path, key):
    for group in ("C0", "P"):
        _trial(tmp_path, group)
    path = tmp_path / "P/eval-300-80/evaluation.json"
    data = json.loads(path.read_text())
    result = data["results"][0]
    if key in ("seed", "episodes", "faults"):
        result["layouts"][0][key] = 1
    elif key in ("sha256", "iteration"):
        result[key] = "stale"
    elif key == "swing_hit_leg_tick_rate":
        result["summary"][key] = 2.
    else:
        data[key] = "mismatch"
    _write(path, data)
    with pytest.raises(ValueError):
        report.collect(tmp_path, groups=["C0", "P"])
