"""Tail live Toy logs. Compare observed sample + update speeds, never extrapolate wall speed."""
import argparse
import json
import math
from pathlib import Path
from statistics import median, quantiles

if __package__:
    from .iteration_profile import _backwards
else:
    from iteration_profile import _backwards


def number(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def vector(row, key):
    v = row.get(key)
    return v if isinstance(v, list) and len(v) == row["world_size"] and all(map(number, v)) else None


def recent(path, last):
    rows = []
    with (path / "metrics.jsonl" if path.is_dir() else path).open("rb") as f:
        for line in _backwards(f):
            try:
                r = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                continue  # torn last line or damaged record
            if not isinstance(r, dict) or type(r.get("iteration")) is not int:
                continue
            n = r.setdefault("world_size", 1)
            if type(n) is not int or n < 1:
                continue
            if "global_envs" not in r and type(r.get("num_envs")) is int:
                r["global_envs"] = n * r["num_envs"]
            if any(type(r.get(k)) is not int or r[k] < 1 for k in ("global_envs", "rollout")):
                continue
            r["volume"] = r["global_envs"] * r["rollout"]
            if n == 1 and "steps_per_s" in r and number(r.get("steps")):
                r["volume"] = r["steps"]  # teacher records actual rows, not cumulative steps
            sample, update = vector(r, "gpu_sample_s"), vector(r, "gpu_update_s")
            dt = None
            if sample and update:
                dt = max(a+b for a, b in zip(sample, update))  # same rank, not sum of maxima
            elif n == 1 and number(r.get("sample_s")) and number(r.get("update_s")):
                dt = r["sample_s"] + r["update_s"]
            elif n == 1:
                dt = r.get("elapsed_s")
            rate = r.get("global_steps_per_second", r.get("steps_per_second") if n == 1 else None)
            if not (number(dt) and dt) and number(rate) and rate:
                dt = r["volume"] / rate
            if number(dt) and dt:
                rows.append(dict(r, seconds=dt))
                if len(rows) == last:
                    break
    if not rows or len({r["world_size"] for r in rows}) != 1:
        raise ValueError(f"{path}: no timed rows or GPU count changed in window")
    manifest = (path if path.is_dir() else path.parent) / "rl.json"
    if manifest.is_file():
        cfg = json.loads(manifest.read_text())
        if not isinstance(cfg, dict):
            raise ValueError(f"{manifest}: malformed RL protocol")
        rows[-1]["protocol"] = {k: v for k, v in cfg.items() if k not in ("world_size", "num_envs")}
    return rows[::-1]


def speed(rows):
    return sum(r["volume"] for r in rows) / sum(r["seconds"] for r in rows)


def intervals(rows):
    return [dict(volume=a["volume"], seconds=b["previous_iteration_s"]) for a, b in zip(rows, rows[1:])
            if a.get("pid") == b.get("pid") and a["iteration"]+1 == b["iteration"]
            and number(b.get("previous_iteration_s")) and b["previous_iteration_s"]]


def mismatch(rows, base):
    if base[0]["world_size"] != 1 or rows[0]["world_size"] <= 1:
        return "need single-GPU baseline and multi-GPU run"
    if any(r.get("rank", 0) != 0 for r in rows):
        return "use primary metrics.jsonl for comparison"
    if rows[0].get("protocol") != base[0].get("protocol"):
        return "different RL manifest or source"
    if len(rows) != len(base):
        return "different window lengths"
    required = "iteration experiment rollout global_envs layout toys seed".split()
    optional = ("profile rl_finetune source_iteration source_sha256 dr_profile vision_dr dr_physics_full_target "
                "dr_vision_heavy_target gait_stage gait_weight ppo_std contact_cone toy_shapes "
                "start_mode student_phase risk_grad_mode k_inputs teacher_iteration base_learning_rate").split()
    for a, b in zip(rows, base):
        for k in required + optional:
            if a.get(k) != b.get(k) or (k in required and a.get(k) is None):
                return f"unmatched or missing {k}"
    return None


def summary(path, rows, base=None):
    n = rows[0]["world_size"]
    result = dict(path=str(path), rows=len(rows), iterations=[rows[0]["iteration"], rows[-1]["iteration"]],
                  world_size=n, global_steps_per_second=round(speed(rows), 2), scope="timed_iteration")
    wall = rows[-1].get("wall_steps_per_second")
    if number(wall):
        result["run_wall_steps_per_second"] = wall  # cumulative since launch, not the tail
    ids = rows[0].get("gpu_ids")
    if isinstance(ids, list) and len(ids) == n and all(r.get("gpu_ids") == ids for r in rows):
        result["gpu_ids"] = ids
    full = intervals(rows)
    if full:
        result.update(full_wall_rows=len(full), full_wall_steps_per_second=round(speed(full), 2))
    peak = [v for r in rows if (v := vector(r, "gpu_peak_mib"))]
    if not peak and n == 1:
        peak = [[r["torch_peak_mib"]] for r in rows if number(r.get("torch_peak_mib"))]
    if peak:
        result["gpu_peak_mib"] = list(map(max, zip(*peak)))
    samples = [v for r in rows if (v := vector(r, "gpu_sample_s"))]
    if samples:
        typical = list(map(median, zip(*samples)))
        result["gpu_sample_median_s"] = [round(x, 4) for x in typical]
        if max(typical) > min(typical) > 0:
            result.update(slowest_sample_rank=typical.index(max(typical)),
                          slow_fast_sample_ratio=round(max(typical)/min(typical), 3))
    sync = [r["max_sync_fraction"] for r in rows if number(r.get("max_sync_fraction"))]
    if sync:
        p95 = quantiles(sync, n=100, method="inclusive")[94] if len(sync) > 1 else sync[0]
        result.update(max_sync_median=round(median(sync), 5), max_sync_p95=round(p95, 5))
    if base:
        if reason := mismatch(rows, base):
            result["comparison_skipped"] = reason
        else:
            ratio = speed(rows) / speed(base)
            result.update(observed_speedup=round(ratio, 4), observed_efficiency=round(ratio/n, 4),
                          baseline_scope="matched_rank0_layout_schedule")
            if full and len(full) == len(rows)-1 == len(ref := intervals(base)):
                ratio = speed(full) / speed(ref)
                result.update(observed_wall_speedup=round(ratio, 4), observed_wall_efficiency=round(ratio/n, 4))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--last", type=int, default=100)
    parser.add_argument("--baseline", type=Path, help="Single GPU, same global batch and logged rank-0 schedule")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.last < 1:
        parser.error("--last must be positive")
    try:
        base = recent(args.baseline, args.last) if args.baseline else None
        reports = [summary(path, recent(path, args.last), base) for path in args.paths]
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(reports, allow_nan=False))
    else:
        for row in reports:
            print(row.pop("path"), " ".join(f"{k}={v}" for k, v in row.items()))


if __name__ == "__main__":
    main()
