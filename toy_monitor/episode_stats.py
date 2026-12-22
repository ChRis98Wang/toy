"""Bounded aggregation beside the training logs. No per-episode data leaves the worker."""

import json
import math
import os
from pathlib import Path

if __package__:
    from .probe import _open


_EPISODE_BYTES = 4 << 20
_EPISODE_LINES = 8192
_GOAL_BINS = ("gentle", "events_only", "force_only", "both")
_MISSES = ("fall", "outside", "timeout", "target_blocked")


def _episode_tail(stream):
    """Scan newest complete lines first. Drop partial records at both boundaries."""
    end = stream.seek(0, os.SEEK_END)
    floor = max(0, end - _EPISODE_BYTES)
    carry = None
    remaining = _EPISODE_LINES
    while end > floor:
        size = min(65536, end - floor)
        end -= size
        stream.seek(end)
        chunk = stream.read(size)
        if len(chunk) != size:
            raise OSError("episode log truncated")
        if carry is None:
            if b"\n" not in chunk:
                continue
            chunk = chunk.rsplit(b"\n", 1)[0]
        else:
            chunk += carry
        lines = chunk.split(b"\n")
        if end:
            carry = lines.pop(0)[:16385]
        for raw in reversed(lines):
            remaining -= 1
            if len(raw) <= 16384:
                try:
                    episode = json.loads(raw)
                except (ValueError, RecursionError):
                    episode = None
                if isinstance(episode, dict):
                    yield episode
            if not remaining:
                return


def _episode_key(row):
    key = row.get("iteration"), row.get("seed"), row.get("toys")
    if all(type(x) is int for x in key):
        return key


def _episode_bin(ep):
    reason = ep.get("reason")
    if ep.get("goal") is False and reason in _MISSES:
        return reason
    if ep.get("goal") is not True or reason != "goal":
        return None
    count, peak = ep.get("toy_events"), ep.get("peak_toy_force_n")
    if (
        type(count) is not int
        or count < 0
        or type(peak) not in (int, float)
        or not 0 <= peak < math.inf
    ):
        return None
    # Same inclusive thresholds as qyro_t1.curriculum.gentle_goal.
    return _GOAL_BINS[int(count > 2) + 2 * int(peak > 60)]


def attach_episode_counts(run):
    """Attach a disjoint histogram only when the exact rollout's count agrees."""
    wanted = {}
    for row in run["rows"][-50:]:
        row.pop("_episodes", None)
        n = row.get("episodes_completed")
        if row.get("continue_on_contact", "block_episodes" in row) is not True:
            continue
        key = _episode_key(row)
        if key and type(n) is int and 0 < n <= _EPISODE_LINES:
            wanted[key] = row
    if not wanted:
        return

    counts = {key: dict.fromkeys(_GOAL_BINS + _MISSES, 0) for key in wanted}
    earliest = min(wanted)[0]
    seen = set()
    try:
        with _open(Path(run["path"]) / "episodes.jsonl") as stream:
            for ep in _episode_tail(stream):
                key = _episode_key(ep)
                if not key:
                    continue
                if key[0] < earliest:
                    break
                if key not in counts:
                    continue
                label = _episode_bin(ep)
                # Use identity only to detect duplicate log lines, never to export it.
                lane, tick = ep.get("env_id"), ep.get("rollout_step")
                if type(lane) is int and type(tick) is int:
                    identity = key, lane, tick
                    if identity in seen:
                        label = None
                    seen.add(identity)
                if label is None:
                    del counts[key]
                else:
                    counts[key][label] += 1
    except (OSError, ValueError):
        return
    for key, bins in counts.items():
        row = wanted[key]
        if sum(bins.values()) != row["episodes_completed"]:
            continue
        rate = row.get("episode_goal_rate")
        if type(rate) in (int, float):
            goals = sum(bins[k] for k in _GOAL_BINS)
            if (
                not 0 <= rate <= 1
                or abs(rate - goals / row["episodes_completed"]) > 1e-6
            ):
                continue
        row["_episodes"] = bins


def episode_line(rows):
    """Summarize only verified rollouts in a contiguous same-layout tail."""
    keys = _GOAL_BINS + _MISSES
    totals = dict.fromkeys(keys, 0)
    available = 0
    for row in rows[-50:]:
        n = row.get("episodes_completed")
        if type(n) is not int or not 0 < n < 2**63:
            continue
        available += n
        bins = row.get("_episodes")
        if not isinstance(bins, dict) or not all(
            type(bins.get(k)) is int and 0 <= bins[k] <= n for k in keys
        ):
            continue
        if sum(bins[k] for k in keys) != n:
            continue
        for key in keys:
            totals[key] += bins[key]

    n = sum(totals.values())
    if not n:
        return ""
    goals = sum(totals[k] for k in _GOAL_BINS)
    result = [f"逐回合匹配 {n}/{available} · 到达 {goals}，轻碰达标 {totals['gentle']}"]
    if goals > totals["gentle"]:
        over_force = totals["force_only"] + totals["both"]
        failed_gentle = goals - totals["gentle"]
        result[0] += (
            f"，仅次数超限 {totals['events_only']}，仅峰值力超限 {totals['force_only']}"
            f"，两项均超 {totals['both']}（>2 次、>60 N）"
            f"，到达但轻碰未达标中峰力超限 {over_force}/{failed_gentle}（{over_force/failed_gentle:.1%}）"
        )
    if n > goals:
        result.append(
            f"未到达 {n - goals} · 摔倒 {totals['fall']}，出界 {totals['outside']}，"
            f"超时 {totals['timeout']}，目标受阻 {totals['target_blocked']}"
            f"，未到达中超时 {totals['timeout']}/{n-goals}（{totals['timeout']/(n-goals):.1%}）"
            f"，全部匹配回合超时率 {totals['timeout']/n:.1%}"
        )
    # Highlight a clear majority of misses, without treating it as a causal diagnosis.
    checks = {
        "events_only": "检查重复触碰和事件代价",
        "force_only": "检查触地速度和冲击峰值",
        "both": "检查重复触碰与冲击来源",
        "fall": "检查支撑与滑移",
        "outside": "检查航点横向偏差",
        "timeout": "检查停滞与净速",
        "target_blocked": "检查落脚目标可达性",
    }
    missed = n - totals["gentle"]
    if missed >= 32:
        for key, check in checks.items():
            if 2 * totals[key] > missed:
                result[-1] += " · 优先" + check
                break
    return "\n".join(result)
