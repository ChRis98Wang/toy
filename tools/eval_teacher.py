"""Matched first-episode evaluation. Run from the Toy root with python -m tools.eval_teacher."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import statistics
import tempfile
import time

DEFAULT_LEVELS = (4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 80)
FEET = ("FL", "FR", "RL", "RR")
FIELD_COUNTERS = ("field_landings", "field_valid_landings", "field_precise", "field_precise_1cm",
                  "field_toy_landings", "field_landing_overlaps", "field_error_sum_cm")


def step_budget(seconds, lead, fov, steps, backend):
    """The task clock is distinct from an optional early stop for smoke tests."""
    if seconds not in (18, 20, 22) or lead not in (0., .15) or fov not in (60, 112):
        raise ValueError("Expected 18/20/22 s, final lead 0/0.15 m and fan FOV 60/112 degrees")
    if backend == "mjlab" and (seconds != 18 or lead != .15 or fov != 112):
        raise ValueError("Custom deadlines and legacy waypoint settings require the Isaac Lab backend")
    horizon = 50 * seconds
    if steps is None:
        return horizon
    if not 1 <= steps <= horizon:
        raise ValueError(f"--steps must be in 1..{horizon} for a {seconds} s episode")
    return steps


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", "--teacher", dest="checkpoint", type=Path, required=True)
    p.add_argument("--levels", "--toys", type=int, nargs="+", default=DEFAULT_LEVELS)
    p.add_argument("--num-envs", type=int, default=10, help="Parallel lanes per difficulty")
    p.add_argument("--parallel-levels", type=int, default=2, help="Isolated simultaneous difficulty processes")
    p.add_argument("--layouts", type=int, default=10)
    p.add_argument("--seed", type=int, default=980001, help="First layout seed, shared across levels")
    p.add_argument("--episode-seconds", type=int, choices=(18, 20, 22), default=18,
                   help="Actual episode clock, including the time remaining in observations")
    p.add_argument("--finish-lead-m", type=float, choices=(0., .15), default=.15,
                   help="Final waypoint offset in metres. 0 reproduces the legacy target.")
    p.add_argument("--fan-fov-deg", type=int, choices=(60, 112), default=112,
                   help="Full angular extent of the waypoint fan, 60 for the legacy sampler")
    p.add_argument("--teacher-v2", action=argparse.BooleanOptionalAction, help="Override the saved planner")
    p.add_argument("--toy-shapes", choices=("classic", "rich", "varied", "mixed-v2", "unseen"),
                   help="Default uses the checkpoint's toy shapes, or classic for old checkpoints")
    p.add_argument("--steps", type=int, help="Optional smoke budget. Defaults to the entire episode")
    p.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    p.add_argument("--backend", choices=("auto", "lab", "mjlab"), default="auto")
    p.add_argument("--contact-cone", choices=("elliptic", "pyramidal"),
                   help="Isaac Lab only. Default uses the saved contact cone, pyramidal for old checkpoints")
    p.add_argument("--lab-graph", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dr-profile", help="Default uses the checkpoint profile")
    p.add_argument("--full-share", type=float, help="Deploy physics only. 0 weak / 1 full")
    p.add_argument("--fmn-root", type=Path, help="C-DR only. Execute the actual FMN frozen teacher and reset path")
    p.add_argument("--out", type=Path, default=Path("runs") / time.strftime("teacher-eval-%Y%m%d-%H%M%S"))
    a = p.parse_args(argv)
    try:
        a.steps = step_budget(a.episode_seconds, a.finish_lead_m, a.fan_fov_deg, a.steps, a.backend)
    except ValueError as exc:
        p.error(str(exc))
    if (min(a.layouts, a.num_envs, a.parallel_levels) <= 0 or a.seed < 0
            or len(set(a.levels)) != len(a.levels) or any(not 0 <= t <= 128 for t in a.levels)):
        p.error("Expected unique levels 0..128, nonnegative seed and positive counts")
    if a.full_share is not None and (not 0 <= a.full_share <= 1 or a.dr_profile not in (None, "deploy")):
        p.error("--full-share requires deploy and a probability in [0,1]")
    if a.contact_cone is not None and a.backend == "mjlab":
        p.error("--contact-cone requires the Isaac Lab backend")
    if a.fmn_root:
        a.fmn_root = a.fmn_root.resolve()
        if not (a.fmn_root / "forget_me_not/t1/distill_env.py").is_file() or a.backend == "mjlab":
            p.error("Expected an FMN Toy distillation checkout and Lab backend")
    if a.device == "cpu":
        a.lab_graph = False
    a.checkpoint = a.checkpoint.expanduser().resolve(strict=True)
    return a


def _mean(rows, key):
    xs = [r[key] for r in rows if r.get(key) is not None]
    return statistics.fmean(xs) if xs else None


def foot_metrics(rows, *, include_slip=True):
    """Pool the same numerators as t1.train.statistics before taking ratios."""
    totals = {}
    keys = FIELD_COUNTERS + (("stance_slip_sum_mps", "stance_slip_steps") if include_slip else ())
    for key in keys:
        values = [r[key] for r in rows if r.get(key) is not None]
        totals[key] = sum(values) if len(values) == len(rows) and rows else None

    def ratio(key, count="field_landings"):
        return totals[key] / totals[count] if totals[count] and totals[key] is not None else None

    if include_slip:
        totals["stance_slip_mps"] = ratio("stance_slip_sum_mps", "stance_slip_steps")
    return dict(**totals, field_precise_rate=ratio("field_precise"),
                field_precise_1cm_rate=ratio("field_precise_1cm"),
                field_toy_rate=ratio("field_toy_landings"),
                field_landing_overlap_rate=ratio("field_landing_overlaps"),
                field_target_error_cm=ratio("field_error_sum_cm", "field_valid_landings"))


def per_foot_metrics(rows):
    return {name: foot_metrics([r.get("per_foot", {}).get(name, {}) for r in rows], include_slip=False)
            for name in FEET}


def summarize(rows):
    """Include failures in the denominator. A smoke truncation has no success estimate."""
    n = len(rows)
    timeout = [r for r in rows if r["reason"] == "timeout"]
    gaps = [r["remaining_m"] for r in timeout if r.get("remaining_m") is not None]
    arrivals = [r for r in rows if r["goal"]]
    truncated = sum(r["reason"] == "truncated" for r in rows)
    goals, clean, gentle = (sum(int(r[k]) for r in rows) for k in ("goal", "clean_goal", "gentle_goal"))
    def rate(count):
        return count / n if n and not truncated else None
    assembly = {}
    if n and all(r.get("wheel_assembly_peak_n") is not None for r in rows):
        hard = sum(r["wheel_assembly_peak_n"] > 60. for r in rows)
        assembly = dict(wheel_assembly_hard_episodes=hard, wheel_assembly_hard_rate=rate(hard),
                        mean_wheel_assembly_peak_n=_mean(rows, "wheel_assembly_peak_n"))
    return dict(episodes=n, goals=goals, clean_goals=clean, gentle_goals=gentle,
                **assembly,
                goal_rate=rate(goals), clean_goal_rate=rate(clean), gentle_goal_rate=rate(gentle),
                timeouts=len(timeout), timeout_rate=rate(len(timeout)), truncated=truncated,
                timeout_no_contact=sum(r.get("toy_events") == 0 for r in timeout),
                timeout_mean_x_m=_mean(timeout, "x_m"), timeout_mean_gap_m=_mean(timeout, "remaining_m"),
                timeout_median_gap_m=statistics.median(gaps) if gaps else None,
                timeout_gap_lt_5cm=sum(g < .05 for g in gaps),
                timeout_gap_lt_10cm=sum(g < .10 for g in gaps),
                timeout_last_second_mps=_mean(timeout, "last_second_mps"),
                goal_mean_seconds=_mean(arrivals, "seconds"), goal_mean_net_mps=_mean(arrivals, "net_forward_mps"),
                goal_last_second_mps=_mean(arrivals, "last_second_mps"),
                goal_mean_peak_forward_500ms_mps=_mean(arrivals, "peak_forward_500ms_mps"),
                mean_dx_m=_mean(rows, "dx_m"), mean_net_mps=_mean(rows, "net_forward_mps"),
                events_per_episode=_mean(rows, "toy_events"), mean_peak_n=_mean(rows, "peak_force_n"),
                mean_steps=_mean(rows, "steps"), mean_friction=_mean(rows, "friction"),
                mean_cmd_delay_ms=_mean(rows, "cmd_delay_ms"),
                mean_feedback_delay_ms=_mean(rows, "feedback_delay_ms"),
                **foot_metrics(rows),
                **{k: sum(r["reason"] == code for r in rows) for k, code in
                   (("falls", "fall"), ("outside", "outside"), ("faults", "fault"),
                    ("collisions", "collision"), ("blocked", "target_blocked"))})


def _write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _level(a, toys, pinned, sha, runner=None):
    if runner is None:
        import torch
        torch.set_num_threads(1)
        from .teacher_rollout import rollout as runner
    folder = a.out / f"toys-{toys}"
    folder.mkdir()
    all_rows, layouts = [], []
    with (folder / "episodes.jsonl").open("x") as f:
        for seed in range(a.seed, a.seed + a.layouts):
            rows = runner(pinned, toys, seed, a.num_envs, a.device, a.lab_graph,
                          episode_seconds=a.episode_seconds, finish_lead_m=a.finish_lead_m, fan_fov_deg=a.fan_fov_deg,
                          steps=a.steps, backend=a.backend, dr_profile=a.dr_profile, toy_shapes=a.toy_shapes, teacher_v2=a.teacher_v2,
                          fmn_root=a.fmn_root, full_share=a.full_share, contact_cone=a.contact_cone)
            if (len(rows) != a.num_envs or {r["lane"] for r in rows} != set(range(a.num_envs))
                    or any(r["seed"] != seed or r["toys"] != toys for r in rows)):
                raise ValueError(f"Incomplete or duplicate lanes at {toys=} {seed=}")
            for r in rows:
                r["sha256"] = sha
                print(json.dumps(r, allow_nan=False), file=f)
            f.flush()
            all_rows.extend(rows)
            layouts.append(dict(seed=seed, **summarize(rows)))
            print(json.dumps(dict(toys=toys, **layouts[-1]), allow_nan=False), flush=True)
    if len({r["continue_on_contact"] for r in all_rows}) != 1:
        raise ValueError("Inconsistent termination policy")
    first = all_rows[0]
    planner = first.get("teacher_v2", False)
    if ((a.teacher_v2 is not None and planner != a.teacher_v2)
            or any(r.get("teacher_v2", False) != planner for r in all_rows)):
        raise ValueError("Inconsistent V2 planner")
    shapes = first.get("toy_shapes", "classic")
    if ((a.toy_shapes is not None and shapes != a.toy_shapes)
            or any(r.get("toy_shapes", "classic") != shapes for r in all_rows)):
        raise ValueError("Inconsistent toy shapes in the evaluation")
    cone = first.get("contact_cone", "pyramidal")
    if (cone not in ("elliptic", "pyramidal") or (a.contact_cone is not None and cone != a.contact_cone)
            or any(r.get("contact_cone", "pyramidal") != cone for r in all_rows)):
        raise ValueError("Inconsistent contact cone in the evaluation")
    meta = dict(toys=toys, trained_toys=first.get("trained_toys"), iteration=first.get("iteration"),
                backend=first.get("backend"), execution=first.get("execution"), toy_shapes=shapes, teacher_v2=planner,
                contact_cone=cone, trained_contact_cone=first.get("trained_contact_cone", "pyramidal"),
                lab_task=first.get("lab_task"), adaptive_speed=first.get("adaptive_speed", False),
                gait=first.get("gait"), teacher_speed=first.get("teacher_speed"), episode_seconds=a.episode_seconds,
                finish_lead_m=a.finish_lead_m, fan_fov_deg=a.fan_fov_deg, goal_x_m=first.get("goal_x_m"),
                dr=first.get("dr_profile", a.dr_profile),
                continue_on_contact=first["continue_on_contact"])
    groups = []
    for field in ("dr_full", "phase", "cmd_delay_ms", "feedback_delay_ms"):
        for value in sorted({r[field] for r in all_rows if r.get(field) is not None}):
            groups.append(dict(toys=toys, group=field, value=value,
                               **summarize([r for r in all_rows if r.get(field) == value])))
    report = dict(**meta, sha256=sha, num_envs=a.num_envs, steps=a.steps,
                  summary=summarize(all_rows), per_foot=per_foot_metrics(all_rows), layouts=layouts, groups=groups)
    _write(folder / "report.json", report)
    if (meta["execution"] == "fmn" and meta["dr"] == "deploy" and meta["continue_on_contact"]
            and a.finish_lead_m == .15 and a.fan_fov_deg == 112 and a.steps == 50 * a.episode_seconds
            and not report["summary"]["truncated"]):
        # FMN checks horizon and physical mix against the current student level.
        ref = dict(task="toys-distill", mode="teacher", toys=toys, toy_shapes=shapes, num_envs=a.num_envs,
                   contact_cone=cone, trained_contact_cone=meta["trained_contact_cone"],
                   lab_task=meta["lab_task"], adaptive_speed=meta["adaptive_speed"],
                   episode_seconds=a.episode_seconds, finish_lead_m=a.finish_lead_m,
                   gait=meta["gait"], teacher_speed=meta["teacher_speed"], fan_fov_deg=a.fan_fov_deg,
                   dr="deploy", physics_full_probability=.75 if a.full_share is None else a.full_share,
                   results=[dict(checkpoint=str(a.checkpoint), sha256=sha, iteration=meta["iteration"],
                                 teacher_toys=meta["trained_toys"], summary=report["summary"], layouts=layouts)])
        _write(folder / "evaluation.json", ref)
    return report


def main(argv=None):
    a = options(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.iterdir()):
        raise FileExistsError("Choose an empty --out directory")
    # One opened inode across processes, even if a trainer replaces latest.pt.
    with tempfile.TemporaryDirectory(prefix="toy-eval-") as tmp:
        pinned = Path(tmp) / "teacher.pt"
        with a.checkpoint.open("rb") as src, pinned.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        with pinned.open("rb") as src:
            sha = hashlib.file_digest(src, "sha256").hexdigest()
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
        _write(a.out / "config.json", dict(**config, sha256=sha))
        reports = {}
        # Lab owns a process-global SimulationContext. Never fork a CUDA context.
        with ProcessPoolExecutor(max_workers=min(len(a.levels), a.parallel_levels),
                                 mp_context=mp.get_context("spawn")) as pool:
            tasks = [pool.submit(_level, a, t, pinned, sha) for t in a.levels]
            for job in as_completed(tasks):
                result = job.result()
                reports[result["toys"]] = result
    ordered = [reports[t] for t in a.levels]
    if len({r["teacher_v2"] for r in ordered}) != 1:
        raise ValueError("Cannot combine different planners")
    config["teacher_v2"] = ordered[0]["teacher_v2"]
    config["toy_shapes"] = ordered[0]["toy_shapes"]
    if len({r["contact_cone"] for r in ordered}) != 1:
        raise ValueError("Cannot combine levels evaluated with different contact cones")
    config["contact_cone"] = ordered[0]["contact_cone"]
    _write(a.out / "config.json", dict(**config, sha256=sha))
    summary = [{**{k: v for k, v in r.items() if k not in ("summary", "per_foot", "layouts", "groups")}, **r["summary"]}
               for r in ordered]
    groups = [g for r in ordered for g in r["groups"]]
    _csv(a.out / "summary.csv", summary)
    _csv(a.out / "per_foot.csv", [dict(toys=r["toys"], foot=name, **r["per_foot"][name])
                                  for r in ordered for name in FEET])
    _csv(a.out / "layouts.csv", [dict(toys=r["toys"], **l) for r in ordered for l in r["layouts"]])
    if groups:
        _csv(a.out / "groups.csv", groups)
    with (a.out / "episodes.jsonl").open("xb") as dst:
        for t in a.levels:
            with (a.out / f"toys-{t}" / "episodes.jsonl").open("rb") as src:
                shutil.copyfileobj(src, dst)
    _write(a.out / "evaluation.json", dict(sha256=sha, toy_shapes=config["toy_shapes"],
                                           contact_cone=config["contact_cone"], config=config,
                                           results=ordered))
    for row in summary:
        print(json.dumps(row, allow_nan=False))
    print(f"Saved teacher evaluation to {a.out}")


if __name__ == "__main__":
    main()
