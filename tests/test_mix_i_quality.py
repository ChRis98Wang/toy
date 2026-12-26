"""Synthetic log checks without Lab, a GPU or private checkpoints."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.mix_i_quality import check_run, compare


def training(i):
    layout, step = divmod(i - 1, 25)
    phase, teacher, explore = (("early", .3, .2) if i <= 500 else
                               ("middle", .1, .4) if i <= 1500 else ("late", 0., .6))
    full, heavy = (1., 1.) if layout // 12 % 2 else (.75, .70)
    row = dict(iteration=i, impact_version="impact_v3", mixed_layout=layout, mixed_layout_step=step, mixed_phase=phase,
               mix_i="mix_i_v1", mixed_until=50_000, student_phase="joint", num_envs=1024,
               teacher_probability=teacher, mix_i_ppo_target=explore, sync_read=True,
               teacher_fraction=round(teacher*1024)/1024, mix_i_ppo_fraction=round(explore*1024)/1024,
               dr_profile="deploy", vision_dr="v25", dr_vision_ramp=1., dr_physics_full_target=full,
               dr_physics_full_share=full, dr_vision_heavy_target=heavy, dr_vision_heavy_share=heavy,
               student_only=dict(faults=0), teacher_only=dict(faults=0), student_updates=1,
               loss=-.1, grad_norm=.2, ppo_samples=24, mix_i_ppo_episodes=int(step == 23),
               mix_i_greedy_episodes=int(step == 24), mix_i_point_draws=10. if step == 20 else 0.,
               device_total_mib=24000, device_update_used_mib=21000, device_sample_used_mib=20000)
    if step:
        row.update(dr_tof_fresh_hz=9., dr_tof_age_ms_mean=100., dr_tof_stress_share=.2,
                   dr_vision_strength_mean=heavy, dr_imu_ms_mean=10., dr_encoder_ms_mean=11.,
                   dr_feedback_ms_mean=8., dr_tof_mount_mm_max=9.9, dr_payload_kg_max=2.9)
    return row


def evaluation(goals=3, seed=7, n=4):
    summary = dict(episodes=n, first_forward_mps=.47, faults=0, goals=goals, clean_goals=1, gentle_goals=goals-1,
                   events_per_episode=4.-goals, mean_peak_n=100.-goals, falls=n-goals,
                   wheel_hard_episodes=n-goals, wheel_hard_rate=(n-goals)/n)
    return dict(mode="student", dr="deploy", vision_dr="v25", toys=4, num_envs=n,
                mix_i_dr=True, eval_full_dr=True, physics_full_probability=1.,
                vision_heavy_probability=1., results=[dict(summary=summary, layouts=[dict(summary, seed=seed)])])


class QualityTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def write(self, rows):
        with (self.root / "metrics.jsonl").open("w") as stream:
            for row in rows:
                print(json.dumps(row), file=stream)

    def test_schedule_and_warning(self):
        rows = [training(i) for i in range(1, 1526)]
        del rows[0]["dr_vision_ramp"], rows[0]["dr_vision_heavy_share"]
        rows[500]["device_free_before_trim_mib"] = 1024
        self.write(rows)
        result = check_run(self.root, 1525)
        self.assertEqual((result["layouts"], result["greedy_episodes"], result["ppo_episodes"],
                          result["point_draws"], result["min_gpu_margin_mib"]), (61, 61, 61, 610, 1024))
        self.assertTrue(result["warnings"])
        json.dumps(result, allow_nan=False)
        with self.assertRaises(ValueError):
            check_run(self.root, 1524)

    def test_faults_and_wrong_settings(self):
        for key, bad in dict(iteration=1, mixed_until=1500, student_phase="ppo", teacher_fraction=.1,
                             mix_i_ppo_fraction=.4, dr_vision_heavy_target=.3, dr_imu_ms_mean=8.,
                             loss=float("inf"), grad_norm=float("nan"), numeric_reset=1,
                             student_only=dict(faults=1), dr_tof_age_ms_mean=0.).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.write([training(1), dict(training(2), **{key: bad})])
                check_run(self.root, 2)

    def test_empty_layout(self):
        for key in ("mix_i_point_draws", "mix_i_ppo_episodes", "mix_i_greedy_episodes",
                    "dr_tof_stress_share", "ppo_samples"):
            self.write(dict(training(i), **{key: 0}) for i in range(1, 26))
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_run(self.root, 25)

    def test_comparison(self):
        base, current = evaluation(2), evaluation()
        delta = compare(base, current)
        self.assertEqual((delta["paired_wins"], delta["events_per_episode_reduction"]), (1, .5))
        self.assertAlmostEqual(delta["mean_peak_n_reduction"], 1 / 98)
        self.assertEqual((delta["goals"], delta["gentle_goal_rate"], delta["events_per_episode"],
                          delta["mean_peak_n"], delta["fall_rate"], delta["wheel_hard_rate"]),
                         (1, .25, -1., -1., -.25, -.25))
        self.assertEqual(compare(current, base)["goals"], -1)
        del current["results"][0]["summary"]["wheel_hard_episodes"]
        del current["results"][0]["summary"]["wheel_hard_rate"]
        self.assertNotIn("wheel_hard_rate", compare(base, current))
        faulty = evaluation()
        faulty["results"][0]["layouts"][0]["epa_reset"] = 1
        for other in (evaluation(seed=8), evaluation(n=8), faulty, dict(current, mix_i_dr=False),
                      dict(current, eval_full_dr=False), dict(current, vision_heavy_probability=.7)):
            with self.assertRaises(ValueError):
                compare(base, other)


def test_impact_cost_logs_are_exclusive_and_required(tmp_path):
    import pytest
    path = tmp_path / "metrics.jsonl"
    base = training(1)
    path.write_text(json.dumps(base))
    check_run(tmp_path, 1, impact_terms=[])
    with pytest.raises(ValueError, match="objective"):
        check_run(tmp_path, 1, impact_terms=["swing"])
    s = dict(base, impact_terms=["swing"], impact_revision="per_leg_v1")
    path.write_text(json.dumps(s))
    with pytest.raises(ValueError, match="mix_i_cost_swing"):
        check_run(tmp_path, 1, impact_terms=["swing"])
    path.write_text(json.dumps(dict(s, mix_i_cost_swing=0.03)))
    check_run(tmp_path, 1, impact_terms=["swing"])
    path.write_text(json.dumps(dict(s, mix_i_cost_swing=0.03, mix_i_cost_wheel=.01)))
    with pytest.raises(ValueError, match="Unexpected"):
        check_run(tmp_path, 1, impact_terms=["swing"])


def test_inactive_impact_preserves_diagnostics_but_cannot_pass(tmp_path):
    import pytest
    for term in ("precision", "swing", "wheel"):
        with (tmp_path / "metrics.jsonl").open("w") as f:
            for i in range(1, 301):
                row = dict(training(i), impact_terms=[term], impact_revision="per_leg_v1")
                row["mix_i_cost_" + term] = 0.
                print(json.dumps(row), file=f)
        with pytest.raises(ValueError, match=f"No positive PPO cost.*{term}"):
            check_run(tmp_path, 300, impact_terms=[term])
        result = check_run(tmp_path, 300, impact_terms=[term], require_active=False)
        assert result["inactive_terms"] == [term]
        assert result["impact_activity"][term]["active_ticks"] is None
        assert result["warnings"]


def test_impact_totals_weight_by_ppo_mask_and_track_coverage(tmp_path):
    import pytest
    rows = [dict(training(i), impact_terms=["precision"], impact_revision="per_leg_v1",
                 mix_i_cost_precision=0., mix_i_cost_precision_ticks=0.,
                 mix_i_precision_observed=4., mix_i_precision_expected=5.) for i in (1, 2)]
    rows[1].update(ppo_samples=8, mix_i_cost_precision=.005, mix_i_cost_precision_ticks=2.)
    path = tmp_path / "metrics.jsonl"

    def check():
        path.write_text("\n".join(map(json.dumps, rows)))
        return check_run(tmp_path, 2, impact_terms=["precision"])

    result = check()
    assert result["inactive_terms"] == []
    assert result["impact_activity"]["precision"] == dict(
        active_iterations=1, active_ticks=2, ppo_samples=32, cost_sum=.04,
        observed=8, expected=10, coverage=.8)
    for key, value in (("mix_i_cost_precision_ticks", 0), ("mix_i_cost_precision_ticks", 9),
                       ("mix_i_precision_observed", 1), ("mix_i_precision_expected", 2)):
        saved = rows[1][key]
        rows[1][key] = value
        with pytest.raises(ValueError):
            check()
        rows[1][key] = saved
    for key in ("mix_i_cost_precision_ticks", "mix_i_precision_observed", "mix_i_precision_expected"):
        del rows[0][key]
    partial = check()["impact_activity"]["precision"]
    assert partial["coverage"] is None and partial["active_ticks"] is None
    assert partial["cost_sum"] == .04
