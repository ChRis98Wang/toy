"""Synthetic CUDA counters and a CPU checkpoint exercise offline validation."""
import json

import pytest
import torch

from tools.check_lab_run import FAULTS, audit, check_run


def smoke():
    rows = []
    captures = actor = physics = 0
    for i in range(1, 21):
        phase = "model_warmup" if i == 1 else "fixed_scan" if i <= 6 else "learned_scan"
        replay = i in (5, 6) or i >= 10
        actor += replay
        captures += i in (5, 10)
        calls = 5 * (40 - int(i <= 2))
        physics = calls if i <= 2 else physics + calls
        row = dict(iteration=i, num_envs=2048, backend="isaaclab", lab_task="cat-waypoint-risk",
                   gait="cat-smooth", action_contract="world_ik_v1", dr_profile="deploy",
                   waypoint_mode="fan", reward_profile="stable-progress", continue_on_contact=True,
                   contact_course="progressive", risk_feedback="on", physics_wm="timed",
                   lab_graph_requested=True, lab_contact_reduction="warp", training_phase=phase, fpm_active=i > 6,
                   wm_only_iters=1, fpm_bootstrap=6, init_iteration=None, actor_lr=0 if i == 1 else 3e-5,
                   policy_iteration=i-1, bptt_steps=0 if i == 1 else 32,
                   configured_imagination_batch=4096, configured_microbatch=4096,
                   imagination_batch=0 if i == 1 else 4096, imagination_microbatch=4096,
                   stage="continue-16", seed=2000, rollout=40, prefill_steps=0, steps=2048*40,
                   elapsed_s=100 if not replay or i in (5, 10) else 2,
                   wm_loss=.5, fpm_loss=0., wm_updates=1, fpm_updates=int(i>1), wm_grad=1., reward=1., lab_iterations_hits=10,
                   physics_replays_this_iter=calls, physics_graph_replays=physics,
                   actor_graph="idle" if i == 1 else "replay" if replay else "warming",
                   actor_replays_this_iter=int(replay), graph_replays=actor, graph_captures=captures,
                   **dict.fromkeys(FAULTS, 0))
        if i > 1:
            row.update(risk_bce=.01, policy_loss=2., critic_loss=4., policy_grad=1.)
        rows.append(row)
    return rows


def test_check_final_and_steady_timing(tmp_path):
    rows = smoke()
    rows[0]["torch_peak_reserved_mib"] = 8230.
    rows[-1]["elapsed_s"] = 4.
    final = rows[-1]
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "progress.json").write_text(json.dumps(dict(status="finished", start=0, record=final)))
    weights = {k: {"weight": torch.ones(2)} for k in ("policy", "critic", "wm", "fpm", "contact_risk")}
    ck = dict(iteration=20, format="qyro_t1_tgi_v1", backend="isaaclab", lab_task="cat-waypoint-risk",
              record=final, learner=dict(weights, physics_mode="timed", action_contract="world_ik_v1", fpm_active=True))
    torch.save(ck, tmp_path / "latest.pt")
    report = check_run(tmp_path)
    assert report["sampled_gpu_peaks"] == {"torch_peak_reserved_mib": 8230.}
    assert report["solver_limits"]["lab_iterations_hits"] == 200
    stable = report["stable_replay"]
    assert stable["fixed_scan"]["samples"] == 1
    learned = stable["learned_scan"]
    assert learned["samples"] == 10 and learned["elapsed_s_p50"] == 2
    assert learned["elapsed_s_p95"] == 3.1 and learned["steps_per_s"] == round(10 * 81920 / 22, 1)
    ck["iteration"] = 19
    torch.save(ck, tmp_path / "latest.pt")
    with pytest.raises(ValueError, match="latest.pt"):
        check_run(tmp_path)
    ck["iteration"] = 20
    weights["wm"]["weight"][0] = float("inf")
    torch.save(ck, tmp_path / "latest.pt")
    with pytest.raises(ValueError, match="nonfinite wm"):
        check_run(tmp_path)


@pytest.mark.parametrize("key,bad", [
    *[(k, 1) for k in FAULTS], ("numeric_reset", None), ("risk_feedback", "shadow"),
    ("policy_loss", float("nan")), ("actor_graph", "off"), ("physics_replays_this_iter", 0),
    ("actor_replays_this_iter", 0), ("num_envs", 128), ("training_phase", "model_warmup"),
    ("iteration", 4), ("wm_updates", 0.), ("init_iteration", 500), ("physics_wm", "baseline"),
])
def test_does_not_accept_missing_or_bad_metrics(key, bad):
    rows = smoke()
    rows[5][key] = bad
    with pytest.raises(ValueError):
        audit(rows, 2048, 20)


def test_first_capture_is_not_steady_replay():
    with pytest.raises(ValueError, match="learned_scan"):
        audit(smoke()[:10], 2048, 10)


def test_rebuild_after_an_active_actor_recreates_the_physics_graph():
    rows = smoke()
    with pytest.raises(ValueError, match="Missing Lab scene rebuild"):
        audit(rows, 2048, 20, require_rebuild=True)
    r = rows[6]
    r.update(lab_rebuild_check=True, lab_scene_reset=True, lab_free_before_release_mib=300.,
             lab_free_after_release_mib=13120.)
    with pytest.raises(ValueError, match="physics replay mismatch"):
        audit(rows, 2048, 20, require_rebuild=True)
    r["physics_replays_this_iter"] -= 5
    calls = 0
    for row in rows[6:]:
        calls += row["physics_replays_this_iter"]
        row["physics_graph_replays"] = calls
    report = audit(rows, 2048, 20, require_rebuild=True)
    assert report["scene_rebuild"] == dict(iteration=7, free_before_mib=300., free_after_mib=13120.)
    del r["lab_free_after_release_mib"]
    with pytest.raises(ValueError, match="rebuild memory"):
        audit(rows, 2048, 20)


@pytest.mark.parametrize("micro", [2048, 1024])
def test_split_replay_needs_all_groups(micro):
    rows = smoke()
    rows[4].update(gpu_free_end_mib=2200, gpu_total_mib=24000)
    rows[5].update(gpu_free_end_mib=3100, gpu_total_mib=24000)
    for r in rows:
        r["configured_microbatch"] = r["imagination_microbatch"] = micro
        r["actor_replays_this_iter"] *= 4096 // micro
        r["graph_replays"] *= 4096 // micro
    result = audit(rows, 2048, 20)
    assert result["captures"] == 2 and result["replays_per_update"] == 4096 // micro
    assert result["min_sampled_gpu_free_end_mib"] == 2200
    rows[-1]["actor_replays_this_iter"] -= 1
    rows[-1]["graph_replays"] -= 1
    with pytest.raises(ValueError, match="counters"):
        audit(rows, 2048, 20)


def test_need_fpm_updates_before_scan_mode_switch():
    rows = smoke()
    for r in rows[:6]:
        r["fpm_updates"] = 0
    with pytest.raises(ValueError, match="FPM"):
        audit(rows, 2048, 20)


def test_reject_policy_loss_during_warmup():
    rows = smoke()
    rows[0]["policy_loss"] = 5.
    with pytest.raises(ValueError, match="warm-up"):
        audit(rows, 2048, 20)


def test_c_smoke_checks_physics_encoder_in_both_policy_phases():
    rows = smoke()
    task = "cat-waypoint-c-dr"
    with pytest.raises(ValueError, match="lab_task"):
        audit(rows, 2048, 20, lab_task=task)
    for r in rows:
        r.update(lab_task=task, event_weight=3.75, toy_limit_n=.5, contact_cost_scale=.5,
                 effective_event_weight=1.875, lab_c_transfer=False, wm_input_dim=405,
                 actor_input_dim=396, physics_dim=187, physics_version=1, wm_dr_encoder_grad=.01,
                 wm_dr_latent_std=.04, wm_full_starts=60., wm_weak_starts=20.,
                 wm_full_dyn1_sum=6., wm_weak_dyn1_sum=1.)
    result = audit(rows, 2048, 20, lab_task=task)
    assert result["wm_dr"]["full"] == dict(starts=1200., dyn1=.1)
    assert result["wm_dr"]["weak"] == dict(starts=400., dyn1=.05)
    for r, n, value in ((rows[1], 2, 4.), (rows[7], 6, 2.)):
        r.update(wm_probe_n=n, wm_probe_dyn1=value, wm_probe_swapped_code_dyn1=1.,
                 wm_probe_swapped_dr_dyn1=3.)
    assert audit(rows, 2048, 20)["wm_dr"]["paired"] == dict(
        samples=8, dyn1=2.5, swapped_code_dyn1=1., swapped_dr_dyn1=3.)
    with pytest.raises(ValueError, match="paired DR probe"):
        audit([rows[0], dict(rows[1], wm_probe_nonfinite=True), *rows[2:]], 2048, 20)
    with pytest.raises(ValueError, match="wm_input_dim"):
        audit([dict(rows[0], wm_input_dim=312), *rows[1:]], 2048, 20)
    for r in rows[6:]:
        r["wm_dr_encoder_grad"] = 0.
    with pytest.raises(ValueError, match="learned_scan"):
        audit(rows, 2048, 20)
