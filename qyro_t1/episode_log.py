"""Report finished episodes independently of TGI rollout boundaries."""

import json
from pathlib import Path
from statistics import fmean

import torch


@torch.no_grad()
def record_episodes(out: Path, batch, info, *, iteration, seed, toys, stage, limit_n, gait):
    """Append pre-reset snapshots and return (rollout metrics, completed rows).

    Per-step totals include ongoing episodes. Episode means include only the
    episodes ending here, even if their first steps were in an earlier rollout.
    """
    # Gather on the simulation device, avoiding a host sync for every lane/field.
    totals = torch.stack((
        info["toy_events"].sum(), info["toy_contact_s"].sum(), info["toy_collision_cost"].mean(),
    )).tolist()
    t, env = batch["done"].nonzero(as_tuple=True)
    reasons = ("target_blocked", "fall", "outside", "goal", "timeout")
    if "numeric_reset" in info:
        reasons = ("numeric_reset", *reasons)
    fields = (
        "episode_steps", "episode_dx_m", "episode_toy_events", "episode_unique_toys",
        "episode_toy_contact_s", "episode_peak_toy_force_n", "episode_mean_event_peak_n",
        "episode_toy_impulse_ns",
    )
    snapshots = torch.stack([t, env, *(info[key][t, env] for key in fields + reasons)], -1).tolist()
    masks = info["episode_toy_mask"][t, env].tolist()
    rows = []
    for snapshot, mask in zip(snapshots, masks, strict=True):
        tick, lane, steps, dx, events, unique, seconds, peak, mean_peak, impulse, *flags = snapshot
        reason = next(name for name, ended in zip(reasons, flags) if ended)
        reached = reason == "goal"
        rows.append(dict(
            iteration=iteration, rollout_step=int(tick) + 1, env_id=int(lane),
            seed=seed, toys=toys, stage=stage, limit_n=limit_n, gait=gait,
            steps=int(steps), dx_m=dx, reason=reason, goal=reached,
            clean_goal=reached and not events, contact_goal=reached and bool(events),
            toy_events=int(events), unique_toys=int(unique), toy_contact_s=seconds,
            toy_ids=[f"toy_{j:03d}" for j, hit in enumerate(mask) if hit],
            peak_toy_force_n=peak, mean_event_peak_n=mean_peak if events else None,
            toy_impulse_ns=impulse,
        ))
    if rows:
        with (out / "episodes.jsonl").open("a", encoding="utf-8") as stream:
            stream.writelines(json.dumps(row, allow_nan=False) + "\n" for row in rows)

    def mean(key):
        return fmean(row[key] for row in rows) if rows else None

    n_events = sum(row["toy_events"] for row in rows)
    net_m = sum(row["dx_m"] for row in rows)
    peak_sum = sum(row["mean_event_peak_n"] * row["toy_events"] for row in rows if row["toy_events"])
    return dict(
        toy_events=int(totals[0]), toy_contact_s=totals[1], toy_collision_cost=totals[2],
        episodes_completed=len(rows),
        episode_goal_rate=mean("goal"),
        episode_clean_goal_rate=mean("clean_goal"),
        episode_contact_goal_rate=mean("contact_goal"),
        episode_mean_toy_events=mean("toy_events"),
        episode_mean_unique_toys=mean("unique_toys"),
        episode_mean_toy_contact_s=mean("toy_contact_s"),
        episode_mean_peak_force_n=mean("peak_toy_force_n"),
        episode_max_peak_force_n=max((row["peak_toy_force_n"] for row in rows), default=None),
        episode_mean_event_peak_n=peak_sum / n_events if n_events else None,
        episode_mean_toy_impulse_ns=mean("toy_impulse_ns"),
        episode_mean_dx_m=mean("dx_m"),
        episode_events_per_net_m=n_events / net_m if net_m > 0 else None,
    ), rows
