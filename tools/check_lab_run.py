"""Offline acceptance for a fresh Waypoint Cat Risk Lab CUDA smoke test.

Read only your own training directory. No simulator, T1 XML or GPU is needed.
Expect --wm-only-iters 1 --fpm-bootstrap 6 with both CUDA graphs enabled.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import pickle

from tools.waypoint_trial import C_EVENT_WEIGHT, PRECISION_TASKS


PHASES = ("model_warmup", "fixed_scan", "learned_scan")
FAULTS = ("numeric_reset", "epa_reset", "excluded_lanes", "lab_epa_hits", "lab_badqacc_hits", "lab_nonfinite_hits")
LIMITS = ("lab_iterations_hits", "lab_ls_iterations_hits")
PEAKS = ("torch_peak_allocated_mib", "torch_peak_reserved_mib")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def describe(rows):
    seconds = sorted(r["elapsed_s"] for r in rows)

    def percentile(q):
        p = (len(seconds) - 1) * q
        i = int(p)
        return round(seconds[i] + (p - i) * (seconds[math.ceil(p)] - seconds[i]), 4)

    return {
        "samples": len(rows),
        "elapsed_s_p50": percentile(.5),
        "elapsed_s_p95": percentile(.95),
        "steps_per_s": round(sum(r["steps"] for r in rows) / sum(seconds), 1),
    }


def audit(rows, num_envs, min_iters, *, require_rebuild=False, lab_task=None):
    require(len(rows) >= min_iters > 0, f"Need {min_iters} complete iterations, got {len(rows)}")
    require(num_envs > 0, "Expected a positive environment count")
    lab_task = lab_task or rows[0].get("lab_task")
    require(lab_task in ("cat-waypoint-risk", *PRECISION_TASKS), "Unknown Lab task")
    settings = dict(backend="isaaclab", lab_task=lab_task, gait=PRECISION_TASKS.get(lab_task, "cat-smooth"),
                    action_contract="world_ik_v1", reward_profile="stable-progress",
                    dr_profile="deploy", waypoint_mode="fan", contact_course="progressive",
                    risk_feedback="on", physics_wm="timed", lab_graph_requested=True, lab_contact_reduction="warp",
                    num_envs=num_envs, continue_on_contact=True, wm_only_iters=1, fpm_bootstrap=6,
                    init_iteration=None)
    if lab_task in PRECISION_TASKS:
        settings.update(physics_dim=187, wm_input_dim=405, actor_input_dim=396, physics_version=1,
                        event_weight=C_EVENT_WEIGHT, toy_limit_n=.5, lab_c_transfer=False)
        if require_rebuild:
            require(rows[0].get("toys") == 64, "C rebuild smoke must start at 64 toys")
    stable = {phase: [] for phase in PHASES[1:]}
    fpm_updates = Counter()
    solver_limits = Counter()
    peaks = {}
    free_end = []
    rebuild = None
    previous_scene = None
    physics = captures = replays = 0
    for i, r in enumerate(rows, 1):
        phase = PHASES[0 if i == 1 else 1 if i <= 6 else 2]
        expected = dict(settings, iteration=i, training_phase=phase, fpm_active=i > 6,
                        policy_iteration=i-1, bptt_steps=0 if i == 1 else 32,
                        **dict.fromkeys(FAULTS, 0))
        for key, value in expected.items():
            require(key in r and r[key] == value,
                    f"#{i} {key} expected {value}, got {r.get(key, 'missing')}")
        if lab_task in PRECISION_TASKS:
            for key in ("wm_dr_encoder_grad", "wm_dr_latent_std", "wm_full_starts", "wm_weak_starts",
                        "wm_full_dyn1_sum", "wm_weak_dyn1_sum"):
                require(finite(r.get(key)) and r[key] >= 0, f"#{i} missing or invalid {key}")
            require(r["wm_full_starts"] + r["wm_weak_starts"] > 0, f"#{i} no DR samples")
            require(finite(r.get("contact_cost_scale")) and 0 < r["contact_cost_scale"] <= 1
                    and r.get("effective_event_weight") == C_EVENT_WEIGHT * r["contact_cost_scale"],
                    f"#{i} incorrect C event cost")
        for key in LIMITS:
            if key in r:
                require(type(r[key]) is int and r[key] >= 0, f"#{i} invalid {key}")
                solver_limits[key] += r[key]
        for key in PEAKS:
            if key in r:
                require(finite(r[key]) and r[key] >= 0, f"#{i} invalid {key}")
                peaks[key] = max(peaks.get(key, 0), r[key])
        if "gpu_free_end_mib" in r:
            free = r["gpu_free_end_mib"]
            require(finite(free) and finite(r.get("gpu_total_mib")) and 0 <= free <= r["gpu_total_mib"],
                    f"#{i} invalid device memory sample")
            free_end.append(free)
        losses = ["wm_loss", "fpm_loss", "wm_grad", "reward"]
        if i > 1:
            losses += ["risk_bce", "policy_loss", "critic_loss", "policy_grad"]
        for key in losses:
            require(finite(r.get(key)), f"#{i} missing or nonfinite {key}")
        require(finite(r.get("wm_updates")) and r["wm_updates"] > 0, f"#{i} missing WM update")
        # A short warm-up can lack touchdown labels. Require real FPM
        # updates in each policy phase, not at every single iteration.
        require(finite(r.get("fpm_updates")) and r["fpm_updates"] >= 0, f"#{i} invalid fpm_updates")
        fpm_updates[phase] += r["fpm_updates"]
        require(finite(r.get("elapsed_s")) and r["elapsed_s"] > 0, f"#{i} invalid elapsed_s")
        require(finite(r.get("actor_lr")) and (r["actor_lr"] == 0 if i == 1 else r["actor_lr"] > 0),
                f"#{i} wrong Actor LR")
        require(r["steps"] == num_envs * (r["rollout"] + r["prefill_steps"]), f"#{i} step count")
        # The simulator graph is scene-local. The optional smoke check also
        # tears down a scene with an active Actor graph before learned scans.
        scene = (r["stage"], r["seed"], i == 1)
        check = r.get("lab_rebuild_check", False)
        if check:
            require(i == 7 and stable["fixed_scan"] and rows[i-2]["actor_graph"] == "replay",
                    f"#{i} expected a rebuild after stable fixed-scan replay")
            before, after = r.get("lab_free_before_release_mib"), r.get("lab_free_after_release_mib")
            require(finite(before) and before >= 0 and finite(after) and after >= 0,
                    f"#{i} missing rebuild memory samples")
            require(r.get("lab_scene_reset") is True and r["actor_graph"] == "warming",
                    f"#{i} missing rebuild or Actor warm-up")
            rebuild = dict(iteration=i, free_before_mib=before, free_after_mib=after)
        fresh = scene != previous_scene or check
        require(r.get("lab_scene_reset", fresh) == fresh, f"#{i} unexpected scene reset")
        previous_scene = scene
        ticks = 5 * (r["steps"] // num_envs - int(fresh))
        physics = ticks if fresh else physics + ticks
        require(ticks > 0 and r["physics_replays_this_iter"] == ticks
                and r["physics_graph_replays"] == physics, f"#{i} physics replay mismatch")

        # Actor counters are cumulative across both phase and scene changes.
        captured = r["graph_captures"] - captures
        replayed = r["graph_replays"] - replays
        batch, micro = r.get("configured_imagination_batch"), r.get("configured_microbatch")
        require(type(batch) is int and type(micro) is int and batch > 0 and micro > 0,
                f"#{i} invalid Actor batch settings")
        micro = min(batch, micro)
        require(batch % micro == 0 and batch == rows[0]["configured_imagination_batch"],
                f"#{i} inconsistent Actor batch settings")
        if i > 1:
            require(r.get("imagination_batch") == batch and r.get("imagination_microbatch") == micro,
                    f"#{i} Actor did not process all requested starts")
        require(captured in (0, 1) and replayed in (0, batch // micro) and captured <= replayed
                and replayed == r["actor_replays_this_iter"], f"#{i} Actor counters disagree")
        if i == 1:
            require(replayed == 0 and r["actor_graph"] == "idle" and "policy_loss" not in r,
                    "Actor updated during model warm-up")
        else:
            require(r["actor_graph"] == ("replay" if replayed else "warming"),
                    f"#{i} missing Actor graph replay or eager fallback")
            if replayed:
                require(captured == (fresh or rows[i-2]["actor_graph"] != "replay" or i == 7),
                        f"#{i} expected capture on first replay only")
            if replayed and not captured and not fresh:
                stable[phase].append(r)
        captures, replays = r["graph_captures"], r["graph_replays"]
    for phase, samples in stable.items():
        require(samples, f"No stable double graph replay in {phase}")
        require(fpm_updates[phase], f"No successful FPM updates in {phase}")
    require(captures >= 2, "Expected separate fixed and learned scan captures")
    require(not require_rebuild or rebuild is not None, "Missing Lab scene rebuild check")
    dr = {}
    if lab_task in PRECISION_TASKS:
        for phase, samples in stable.items():
            require(any(r["wm_dr_encoder_grad"] > 0 and r["wm_dr_latent_std"] > 0 for r in samples),
                    f"{phase} has no active DR encoder during steady replay")
        dr = dict(encoder_grad_max=max(r["wm_dr_encoder_grad"] for r in rows),
                  latent_std_max=max(r["wm_dr_latent_std"] for r in rows))
        # Older pre-diagnostic logs remain readable. This is a wiring check,
        # not a requirement that an untrained WM already benefit from DR.
        probes = [r for r in rows if "wm_probe_n" in r]
        if probes:
            keys = ("wm_probe_dyn1", "wm_probe_swapped_code_dyn1", "wm_probe_swapped_dr_dyn1")
            for r in probes:
                require(not r.get("wm_probe_nonfinite") and type(r["wm_probe_n"]) is int
                        and 2 <= r["wm_probe_n"] <= num_envs
                        and all(finite(r.get(k)) and r[k] >= 0 for k in keys),
                        f"#{r['iteration']} invalid paired DR probe")
            n = sum(r["wm_probe_n"] for r in probes)
            dr["paired"] = {"samples": n, **{
                k.removeprefix("wm_probe_"): sum(r[k] * r["wm_probe_n"] for r in probes) / n
                for k in keys
            }}
        for group in ("full", "weak"):
            n = sum(r[f"wm_{group}_starts"] for r in rows)
            dr[group] = dict(starts=n, dyn1=sum(r[f"wm_{group}_dyn1_sum"] for r in rows) / n if n else None)
    return dict(iterations=len(rows), num_envs=num_envs, lab_task=lab_task, wm_dr=dr,
                captures=captures, actor_replays=replays,
                scene_rebuild=rebuild,
                imagination_batch=batch, imagination_microbatch=micro, replays_per_update=batch // micro,
                min_sampled_gpu_free_end_mib=min(free_end, default=None),
                warmup=describe(rows[:1]), stable_replay={k: describe(v) for k, v in stable.items()},
                fpm_updates=dict(fpm_updates), solver_limits=dict(solver_limits), sampled_gpu_peaks=peaks)


def check_run(folder, num_envs=2048, min_iters=20, *, require_rebuild=False, lab_task=None):
    with (folder / "metrics.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    report = audit(rows, num_envs, min_iters, require_rebuild=require_rebuild, lab_task=lab_task)
    last = rows[-1]
    progress = json.loads((folder / "progress.json").read_text())
    require(progress.get("status") == "finished" and progress.get("start") == 0
            and progress.get("record") == last, "Expected finished progress.json matching the final row")
    path = folder / "latest.pt"
    require(path.stat().st_size > 0, "Empty latest.pt")
    import torch
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    require(checkpoint["iteration"] == last["iteration"] and checkpoint["record"] == last
            and checkpoint["format"] == "qyro_t1_tgi_v1"
            and checkpoint["backend"] == last["backend"] and checkpoint["lab_task"] == last["lab_task"],
            "latest.pt does not match metrics.jsonl")
    learner = checkpoint["learner"]
    if last["lab_task"] in PRECISION_TASKS:
        require(learner.get("physics_dim") == 187 and learner.get("physics_version") == 1
                and checkpoint.get("domain", {}).get("profile") == "deploy", "Invalid deploy WM checkpoint")
        for key, shape in (("drive.encoder.0.weight", (64, 163)), ("drive.encoder.2.weight", (32, 64)),
                           ("net.0.weight", (1024, 405))):
            weight = learner["wm"].get(key)
            require(torch.is_tensor(weight) and tuple(weight.shape) == shape, f"Invalid WM {key}")
    require(learner["physics_mode"] == last["physics_wm"] and learner["action_contract"] == last["action_contract"]
            and learner["fpm_active"], "Incompatible final learner")
    for key in ("policy", "critic", "wm", "fpm", "contact_risk"):
        weights = [x for x in learner[key].values() if torch.is_tensor(x) and x.is_floating_point() and x.numel()]
        require(weights and all(torch.isfinite(x).all() for x in weights), f"Empty or nonfinite {key} in latest.pt")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--min-iters", type=int, default=20)
    parser.add_argument("--require-rebuild", action="store_true")
    parser.add_argument("--lab-task", choices=("cat-waypoint-risk", *PRECISION_TASKS))
    args = parser.parse_args()
    try:
        report = check_run(args.run_dir, args.num_envs, args.min_iters, require_rebuild=args.require_rebuild,
                           lab_task=args.lab_task)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, EOFError, pickle.UnpicklingError) as error:
        parser.exit(1, f"FAIL {error}\n")
    print(json.dumps({"status": "PASS", **report}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
