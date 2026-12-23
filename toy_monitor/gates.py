"""Explain recorded Toy curriculum windows without importing the trainer or simulator."""

import math

from .insights import _course, _number, _phase

# Common rules in tools/strict_course.py and qyro_t1/curriculum.py. Per-level
# event, force and gentle thresholds must come from the measured block itself.
_GOAL = 65
_MIN_EPISODES = 32
_ACTION = {"hold": "维持", "promote": "升级", "demote": "降级"}


def _count(x):
    if _number(x) and 0 <= x < 2**53 and int(x) == x:
        return int(x)


def _rate(x):
    if _number(x) and 0 <= x <= 1:
        return float(x)


def _closed(row, prefix):
    return str(row.get(prefix + "decision")) in _ACTION or (
        prefix == "strict_"
        and not row.get("strict_decision")
        and row.get("strict_complete") == 1
    )


def _successes(r, n):
    if n is None:
        return None
    if "strict_successes" in r:
        count = _count(r["strict_successes"])
        return count if count is not None and count <= n else None
    if n == 0:
        return 0
    # Some older scalar exports only contain the rate. Do not turn a rounded
    # partial percentage into a precise count unless it identifies a whole count.
    rate = _rate(r.get("strict_success_rate"))
    if rate is not None and abs(rate * n - round(rate * n)) < 1e-3:
        return round(rate * n)


def _score(r, strict):
    n = _count(r.get("strict_episodes" if strict else "block_episodes"))
    if n == 0:
        return None
    if strict:
        successes = _successes(r, n)
        if successes is not None:
            return successes / n
    return _rate(r.get("strict_success_rate" if strict else "block_gentle_goal_rate"))


def _decision(r, prefix):
    name = _ACTION.get(str(r.get(prefix + "decision")), "已结算")
    nxt = _count(r.get(prefix + "next_toys"))
    if nxt is not None and (name in ("升级", "降级") or nxt != r.get("toys")):
        name += f"→{nxt}玩具"
    return name


def _trail_entry(r, strict, prefix):
    def count(key):
        v = _count(r.get(key))
        return "—" if v is None else str(v)

    def percent(v):
        return f"{v:.1%}" if v is not None else "—"

    score = percent(_score(r, strict))
    speed = f"{r['teacher_speed']:.2f}m/s档 " if _number(r.get("teacher_speed")) else ""
    rate = (
        "严格" + score
        if strict
        else "到达" + percent(_rate(r.get("block_goal_rate"))) + " 轻碰" + score
    )
    return (
        f"#{r['iteration']} 种子{count('seed')} {count('toys')}玩具 "
        f"{speed}{count(prefix + 'episodes')}回合 {rate} {_decision(r, prefix)}"
    )


def _history(card, rows, strict, prefix):
    now = rows[-1]
    stop, toys = _count(now.get("iteration")), _count(now.get("toys"))
    if stop is None:
        return "", None
    # The cache includes decisions newer than a historical export. Merge by
    # iteration before filtering: the visible tail may supersede a cached row.
    merged = {}
    for source in ((card.get("_decisions") or ()), rows):
        for r in source:
            step = _count(r.get("iteration"))
            if step is not None and step <= stop:
                if _closed(r, prefix):
                    merged[step] = r
                else:
                    merged.pop(step, None)
    closed = [merged[i] for i in sorted(merged)]
    previous = None
    for r in reversed(closed):
        if (r["iteration"] < stop and toys is not None and _count(r.get("toys")) == toys
                and all(r.get(k) == now.get(k) for k in ("teacher_speed", "adaptive_speed"))):
            previous = _score(r, strict)
            break
    trail = " ｜ ".join(_trail_entry(r, strict, prefix) for r in closed[-3:])
    return ("最近结算 · " + trail if trail else ""), previous


def _strict(r, result, closed):
    n, size = (_count(r.get(k)) for k in ("strict_episodes", "strict_window"))
    result["threshold"] = _GOAL / 100
    if n is None or not size or n > size:
        return "严格门槛65%，缺少有效窗口计数"
    left = size - n
    result.update(progress=n / size, remaining=f"待{left}回合" if left else "已收齐")
    required = (_GOAL * size + 99) // 100
    goal = f"严格需{required}/{size}（{_GOAL}%）"
    successes = _successes(r, n)
    if successes is None:
        lo, hi = (_rate(r.get(k)) for k in ("strict_rate_min", "strict_rate_max"))
        if lo is not None and hi is not None and lo <= hi:
            if left and lo >= result["threshold"]:
                return goal + "，剩余全失败仍达标"
            if hi < result["threshold"]:
                return goal + f"，本窗最高仅{hi:.2%}"
        return goal + "，缺少准确成功数"
    goal += f"，已成功{successes}次"
    need = required - successes
    if not left or closed:
        return goal + ("，本窗达标" if need <= 0 else f"，差{need}次成功")
    if need <= 0:
        return goal + "，剩余全失败仍达标"
    if need > left:
        return goal + f"，剩余全成功仍差{need - left}次"
    return goal + f"，余下{left}回合需再成功{need}次"


def _block_progress(r, result, n):
    elapsed, limit = r.get("block_elapsed_s"), r.get("block_min_seconds")
    missing = []
    if _number(elapsed) and _number(limit) and 0 <= elapsed and 0 < limit:
        if n is not None:
            result["progress"] = min(1.0, n / _MIN_EPISODES, elapsed / limit)
        if elapsed < limit:
            missing.append(f"还差{math.ceil(limit - elapsed)}秒")
    if n is not None and n < _MIN_EPISODES:
        missing.append(f"待{_MIN_EPISODES - n}回合")
    result["remaining"] = "，".join(missing) or (
        "已收齐" if result["progress"] == 1 else ""
    )


def _contact(r, result):
    n = _count(r.get("block_episodes"))
    _block_progress(r, result, n)
    target = result["threshold"] = _rate(r.get("block_required_gentle_rate"))
    if not n:
        return "无完整回合" if n == 0 else "缺少窗口回合数"
    goal, gentle = (
        _rate(r.get(k)) for k in ("block_goal_rate", "block_gentle_goal_rate")
    )
    gaps = []
    if goal is not None and goal < _GOAL / 100 - 1e-7:
        gaps.append(f"到达距{_GOAL}%差{_GOAL - goal * 100:.2f}个百分点")
    # Only the impact checks can be bypassed. Reaching the goal still matters.
    if gentle is not None and gentle >= 0.50:
        if goal is None:
            gaps.append("到达率缺失")
        elif not gaps:
            gaps.append("本窗指标达标")
        return "，".join([*gaps, "轻碰≥50%，豁免次数和峰力检查"])
    if gentle is not None and target is not None and gentle < target - 1e-7:
        gaps.append(f"轻碰距{target * 100:.4g}%差{100 * (target - gentle):.2f}个百分点")
    for value, cap, label, unit in (
        ("block_mean_toy_events", "block_mean_events_limit", "每回合事件", "次"),
        ("block_mean_peak_force_n", "block_mean_peak_limit_n", "平均峰力", "N"),
    ):
        x, limit = r.get(value), r.get(cap)
        if _number(x) and _number(limit) and x > limit >= 0:
            gaps.append(f"{label}比{limit:g}{unit}上限高{x - limit:.3g}{unit}")
    if gaps:
        return "，".join(gaps)
    reason = {
        "pass": "本窗指标达标",
        "goal_rate": "到达率不足",
        "gentle_rate": "轻碰率不足",
        "mean_events": "事件次数超限",
        "mean_peak": "平均峰力超限",
    }
    return reason.get(str(r.get("block_gate_result")), "已知指标未超限，门槛判定缺失")


def gates(card, rows) -> dict:
    """Return a decision summary for the selected endpoint, never a future one."""
    r = rows[-1] if rows else {}
    strict = _course(r) == "严格" or "strict_decision" in r or "strict_window" in r
    prefix = "strict_" if strict else "block_"
    result = dict(
        gate="",
        trail="",
        previous=None,
        progress=None,
        remaining="",
        threshold=None,
        streak=None,
        strict=strict,
    )
    if not strict and _course(r) == "—" and "block_decision" not in r:
        return result
    if _phase(r) == "模型预热" or r.get(prefix + "decision") == "warmup":
        result["gate"] = "模型预热，暂不判定课程"
        return result
    result["trail"], result["previous"] = _history(card, rows, strict, prefix)
    closed = _closed(r, prefix)
    message = _strict(r, result, closed) if strict else _contact(r, result)
    if closed:
        result.update(progress=1.0, remaining="已结算")
    parts = [_decision(r, prefix) if closed else "未结算", message]
    streak = r.get(prefix + "streak")
    if _number(streak) and streak in (-1, 0, 1):
        result["streak"] = int(streak)
    if r.get(prefix + "decision") not in ("promote", "demote"):
        status = {1: "已过1/2窗", -1: "到达率连续1窗低于25%"}
        parts.append(status.get(result["streak"], "升级需连过2窗"))
    elif r.get(prefix + "decision") == "demote":
        reason = r.get(prefix + "demotion_reason")
        if reason == "low_goal":
            parts.append("到达率连续2窗低于25%")
        elif reason == "high_impact":
            parts.append("连续3窗重碰")
    if not strict and _count(r.get("block_impact_streak")) in (1, 2):
        parts.append(f"重碰连续{int(r['block_impact_streak'])}/3窗")
    if r.get(prefix + "demote_guard") == 1:
        parts.append("降级保护中")
    result["gate"] = "，".join(parts)
    return result
