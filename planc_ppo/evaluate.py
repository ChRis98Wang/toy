"""Evaluate each trained actor on paired phases, with per-step first-contact evidence."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

LEGS = ("FL", "FR", "RL", "RR")
EPISODE = ("goal", "fail", "fall", "blocked", "outside", "events", "peak_n", "contact_s",
           "x_m", "first_time_s", "first_force_n", "first_body", "first_toy")
EVENT = ("plan_id", "touchdown", "missed", "safe", "measured", "touchdown_substep",
         "error_m", "center_error_m", "time_error_s", "goal_w", "pressure_w", "center_w")
SPLITS = {"validation": range(301, 321), "test": range(401, 451)}


def finite(x):
    if isinstance(x, list):
        return [finite(v) for v in x]
    return None if isinstance(x, float) and not math.isfinite(x) else x


def percentiles(values):
    valid = [x for x in values if x is not None]
    if not valid:
        return {"count": 0, "median": None, "p95": None}
    median, p95 = np.percentile(valid, [50, 95])
    return dict(count=len(valid), median=float(median), p95=float(p95))


def summarize(rows):
    """Count every lane, including blocked plans, timeouts and falls."""
    if not rows or len({r["protocol"] for r in rows}) != 1:
        raise ValueError("Expected episodes from one contact protocol")
    n = len(rows)
    events = [e for r in rows for e in r["landings"]]
    result = {}
    for name, legs in zip((*LEGS, "front", "rear", "all"), (*LEGS, LEGS[:2], LEGS[2:], LEGS)):
        attempts = [e for e in events if e["leg"] in legs]
        td = [e for e in attempts if e["touchdown"]]
        missed = sum(bool(e["missed"]) for e in attempts)
        result[name] = dict(
            attempts=len(attempts), missed=missed, missed_rate=missed/len(attempts) if attempts else None,
            touchdown=len(td), safe_rate=sum(e["safe"] for e in td)/len(td) if td else None,
            safe_per_attempt=sum(e["safe"] for e in td)/len(attempts) if attempts else None,
            absolute_pressure_xy_m=percentiles([e["error_m"] for e in td if e["measured"]]),
            absolute_center_xy_m=percentiles([e["center_error_m"] for e in td]),
            abs_timing_s=percentiles([abs(e["time_error_s"]) for e in td]))
    progress = sum(max(0., r["x_m"]) for r in rows)
    count = sum(r["events"] for r in rows)
    return dict(protocol=rows[0]["protocol"], episodes=n, reasons=dict(Counter(r["reason"] for r in rows)),
                goal_rate=sum(r["goal"] for r in rows)/n, clean_goal_rate=sum(r["clean"] for r in rows)/n,
                phases={str(p): dict(episodes=len(group), clean_goal_rate=sum(r["clean"] for r in group)/len(group))
                        for p in (0., .5) if (group := [r for r in rows if r["phase"] == p])},
                peak_n=max(r["peak_n"] for r in rows), events=count, events_per_forward_m=count/progress if progress else None,
                contact_s=sum(r["contact_s"] for r in rows), foot=result)


@torch.no_grad()
def paired(env, actor, key, steps, strict=True):
    """One initial episode per lane. Ignore auto-reset samples after the first terminal."""
    obs, _ = env.reset()
    if obs[key].shape[0] != 2 or steps <= 0:
        raise ValueError("Need two paired lanes and a positive rollout length")
    history = []
    live = torch.ones(2, dtype=torch.bool, device=obs[key].device)
    for _ in range(steps):
        obs, _, term, timeout, info = env.step(actor(obs[key]).clamp(-1, 1))
        s = info["planc"]
        # Runtime snapshots are immutable through auto reset.
        history.append({k: s[k] for k in (*EPISODE, *EVENT)} | {"live": live})
        live = live & ~(term.bool().view(2) | timeout.bool().view(2))
        if not live.any():
            break
    data = {k: torch.stack([s[k] for s in history]).cpu() for k in history[0]}
    records = []
    for i in range(2):
        end = int(data["live"][:, i].sum()) - 1
        row = {k: data[k][end, i].item() for k in EPISODE}
        body = int(row["first_body"])
        row["first_body_name"] = env.bridge.body_names[body] if body >= 0 else None
        row["clean"] = bool(row["goal"] and row["events"] == 0)
        row["phase"], row["steps"] = .5*i, end+1
        row["protocol"] = "strict" if strict else "continue"
        row["reason"] = next((label for label, value in (
            ("collision", strict and row["events"] > 0), ("fall", row["fall"]), ("outside", row["outside"]),
            ("target_blocked", row["blocked"]), ("goal", row["goal"]), ("other_failure", row["fail"]))
                              if value), "timeout")
        row["landings"] = []
        for t, leg in ((data["touchdown"] | data["missed"])[:end+1, i]).nonzero().tolist():
            event = {k: finite(data[k][t, i, leg].tolist()) for k in EVENT}
            event.update(leg=LEGS[leg], step=t+1)
            row["landings"].append(event)
        records.append(row)
    return records


def unique_result(row, goal):
    """One attempt per episode, even when no plan survives until contact."""
    first = next((e for e in row["landings"] if e["leg"] == "FL"), None)
    def error(key):
        if not first or not first["touchdown"] or None in first[key][:2]:
            return None
        return math.dist(first[key][:2], goal[:2])
    center = error("center_w")
    return dict(center_m=center, pressure_m=error("pressure_w"),
                hit=bool(center is not None and center <= .012 and first["safe"]))


def evaluate(paths, asset, device, toys, seeds, steps, output, *, speed=.2, strict=True,
             unique=None, start_stop=False):
    from .learning import load_policy, checkpoint
    from .tasks import make_env, TASKS
    if not seeds or len(set(seeds)) != len(seeds) or not any(set(seeds) <= set(r) for r in SPLITS.values()):
        raise ValueError("Use unique seeds from only one reserved split")
    if unique:
        from .unique import target
        if toys or start_stop or speed != .2 or len(seeds) != 1:
            raise ValueError("Use one seed and fixed 0.2 m/s without --toys or --start-stop")
    digest = hashlib.sha256(Path(asset).read_bytes()).hexdigest()
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    report = output.with_suffix(".summary.json")
    if report.exists() or output == report:
        raise FileExistsError(report)
    summaries = []
    with output.open("x") as log:
        for path in paths:
            start = time.monotonic()
            state = checkpoint(path)
            if state["domain"] != "isaaclab" or state["asset_sha256"] != digest:
                raise ValueError("Expected Isaac Lab checkpoint from this T1 asset")
            task = next(k for k, v in TASKS.items() if v == (state["stage"], state["student"]))
            actor, key = load_policy(path, device)
            meta = dict(checkpoint=str(path), task=task, actor=key, iteration=state["iteration"],
                        sim_targets=key != "student_a", asset_sha256=digest, toys=toys, speed=speed,
                        physics_hz=500, policy_hz=50, start_stop=start_stop, unique=unique)
            rows = []
            for seed in seeds:
                env = make_env(asset=asset, num_envs=2, device=device, seed=seed, layout_seed=seed, toys=toys,
                               stage=state["stage"], student=state["student"], phase="paired", evaluation=True,
                               continue_on_contact=not strict, speed=speed, unique=unique)
                try:
                    env.planc_runtime.start_stop = start_stop
                    for row in paired(env, actor, key, steps, strict):
                        row.update(meta, seed=seed)
                        if unique:
                            row["unique_fl"] = unique_result(row, target(unique))
                        rows.append(row)
                        print(json.dumps(row, allow_nan=False), file=log, flush=True)
                finally:
                    env.close()
            summary = dict(meta, **summarize(rows), elapsed_s=time.monotonic()-start)
            if unique:
                summary["unique_fl_by_phase"] = {str(r["phase"]): r["unique_fl"] for r in rows}
            summaries.append(summary)
            print(json.dumps(summary, allow_nan=False), flush=True)
    report.write_text(json.dumps(summaries, indent=2, allow_nan=False) + "\n")
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True, nargs="+")
    p.add_argument("--asset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--toys", type=int, default=0)
    p.add_argument("--unique", choices=("left", "right"))
    p.add_argument("--start-stop", action="store_true")
    p.add_argument("--steps", type=int, default=900)
    p.add_argument("--speed", type=float, default=.2)
    p.add_argument("--continue-on-contact", action="store_true")
    p.add_argument("--split", choices=SPLITS, default="validation")
    p.add_argument("--seeds", nargs="+", type=int)
    a = p.parse_args()
    seeds = a.seeds or list(SPLITS[a.split])[:1 if a.unique else None]
    if not set(seeds) <= set(SPLITS[a.split]):
        p.error("Seeds outside the selected split")
    evaluate(a.checkpoint, a.asset, a.device, a.toys, seeds, a.steps, a.output,
             speed=a.speed, strict=not a.continue_on_contact, unique=a.unique, start_stop=a.start_stop)


if __name__ == "__main__":
    main()
