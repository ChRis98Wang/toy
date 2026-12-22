"""Small, offline summaries of data reported by strict_timed and TensorBoard."""

import math
from statistics import median

from . import distill

_PHASES = {"model_warmup": "模型预热", "fixed_scan": "固定中心", "learned_scan": "预测中心"}
_TIMERS = ("collect_ms", "metrics_ms", "wm_ms", "fpm_risk_ms", "features_ms", "actor_ms", "critic_ms")
_MEMORY = ("torch_allocated_mib", "torch_reserved_mib", "torch_peak_allocated_mib", "torch_peak_reserved_mib")
_RATES = ("strict_success_rate", "block_goal_rate", "block_gentle_goal_rate", "block_clean_goal_rate")


def _number(x):
    return (type(x) is float and math.isfinite(x)) or (type(x) is int and x.bit_length() < 1024)


def _median(values):
    data = [v for v in values if _number(v) and v >= 0]
    if data:
        value = float(median(data))
        return value if math.isfinite(value) else None


def _sps(r):
    rate = r.get("steps_per_s")
    if _number(rate) and rate >= 0:
        return rate
    steps, elapsed = r.get("steps"), r.get("elapsed_s")
    if _number(steps) and _number(elapsed) and elapsed > 0:
        return steps / elapsed


def _phase(r):
    if r.get("training_phase"):
        return _PHASES.get(str(r["training_phase"]), "—")
    # Never assume the default 300 / 1500 cutoffs for a custom or old run.
    step, wm, fpm = (r.get(k) for k in ("iteration", "wm_only_iters", "fpm_bootstrap"))
    if _number(step) and _number(wm):
        if step <= wm:
            return "模型预热"
        if _number(fpm):
            return "固定中心" if step <= fpm else "预测中心"
    return "—"


def _course(r):
    stage = str(r.get("stage", ""))
    if "strict_episodes" in r or stage.startswith("strict-") or "strict_success_rate" in r:
        return "严格"
    if r.get("contact_course") == "progressive":
        return "渐进"
    if stage.startswith("continue-") or "block_episodes" in r or r.get("continue_on_contact"):
        return "接触"
    return "—"


def _graph(rows, alerts):
    r = rows[-1]
    state = str(r.get("actor_graph", ""))
    if state == "capture_failed":
        alerts.append("CUDA 图捕获失败，已切回普通执行")
        return "已回退"
    if state != "replay":
        return {"off": "未启用", "idle": "未开始", "warming": "预热中", "split_eager": "分批执行"}.get(
            state, "待确认"
        )
    captures, count = r.get("graph_captures"), r.get("graph_replays")
    if not (_number(captures) and captures >= 1 and _number(count) and count >= 1):
        return "待确认"
    if len(rows) > 1:
        p = rows[-2]
        if (
            p.get("actor_graph") == "replay"
            and p.get("graph_captures") == captures
            and _number(p.get("iteration"))
            and p["iteration"] + 1 == r.get("iteration")
            and _number(p.get("graph_replays"))
            and p["graph_replays"] > 0
            and all(p.get(k) == r.get(k) for k in ("seed", "toys", "training_phase"))
        ):
            if count > p["graph_replays"]:
                return "连续回放"
            if count == p["graph_replays"]:
                alerts.append("连续两轮显示 replay，但回放计数未增加")
    return "已回放"


def _evidence(rows, course):
    # Preserve the original identity of an older non-empty window after a reset.
    # Neither timing nor last-window values are copied into the active row.
    window, timings = {}, {}
    for r in reversed(rows):
        if not timings and any(_number(r.get(k)) for k in _TIMERS):
            timings = {k: r[k] for k in ("iteration", *_TIMERS, *_MEMORY) if _number(r.get(k))}
        prefix = "strict_" if _course(r) == "严格" else "block_"
        episodes = r.get(prefix + "episodes")
        if not window and _number(episodes) and episodes > 0 and _course(r) == course:
            window = {
                k: v
                for k, v in r.items()
                if (k.startswith(prefix) or k in ("iteration", "toys", "seed", "stage", "contact_course"))
                and (v is None or isinstance(v, (str, bool)) or _number(v))
            }
        if window and timings:
            break
    return window, timings


def _describe(r, phase, course, recent):
    if phase == "模型预热":
        return "WM 和 FPM 正在预热，暂不更新策略或判定课程。"
    if course == "—" or not any(k in r for k in ("strict_episodes", "block_episodes")):
        for key in ("reward", "mean_reward", "Train/mean_reward", "Train/reward", "episode_reward"):
            if _number(r.get(key)):
                # TensorBoard runs without a Toy curriculum still have useful learning curves.
                if len(recent) >= 20 and all(
                    _number(x.get(key)) and x.get("toys") == r.get("toys") and x.get("seed") == r.get("seed")
                    for x in recent[:20]
                ):
                    last = median(x[key] for x in recent[:10])
                    previous = median(x[key] for x in recent[10:20])
                    return (
                        f"最新奖励 {r[key]:.4g}。近 10 条奖励中位数 {last:.4g}，此前 10 条为 {previous:.4g}。"
                    )
                return f"最新奖励 {r[key]:.4g}，没有课程窗口数据。"
        return "暂无课程窗口数据。" if r else "等待首条训练记录。"

    strict = course == "严格"
    prefix = "strict_" if strict else "block_"
    n = r.get(prefix + "episodes")
    if not _number(n) or n < 0:
        return "缺少有效回合数。"
    if n == 0:
        return "当前窗口尚无完整回合，暂不能判断到达率。"

    def rate(key, label):
        x = r.get(key)
        return f"，{label} {x:.1%}" if _number(x) and 0 <= x <= 1 else ""

    if strict:
        size = r.get("strict_window")
        msg = f"{n:g}/{size:g} 回合" if _number(size) else f"{n:g} 回合"
        msg += rate("strict_success_rate", "严格到达")
    else:
        msg = f"{n:g} 回合" + rate("block_goal_rate", "到达") + rate("block_gentle_goal_rate", "轻碰达标")

    decision, nxt = r.get(prefix + "decision"), r.get(prefix + "next_toys")
    if decision in ("promote", "demote"):
        action = "升级" if decision == "promote" else "降级"
        return msg + "。" + action + (f"至 {nxt:g} 个玩具。" if _number(nxt) else "。")
    if decision == "collect":
        elapsed, limit = r.get("block_elapsed_s"), r.get("block_min_seconds")
        if not strict and _number(elapsed) and _number(limit) and elapsed < limit:
            return msg + f"。时间门槛还差 {math.ceil(limit - elapsed)} 秒。"
        if not strict and course == "渐进" and n < 32:
            return msg + f"。还需 {32 - n:g} 个完整回合。"
        return msg + "。窗口仍在收集。"
    if decision == "hold":
        if r.get(prefix + "streak") == 1:
            return msg + "。已连续达标一窗，维持当前档。"
        reason = {
            "goal_rate": "到达率不足",
            "gentle_rate": "轻碰达标率不足",
            "mean_events": "平均事件数超限",
            "mean_peak": "平均峰值力超限",
        }
        why = reason.get(str(r.get("block_gate_result"))) if not strict else None
        return msg + "。" + (why + "，" if why else "") + "维持当前档。"
    return msg + "。"


def summarize(rows: list[dict]) -> dict:
    """Summarize ordered records without interpolating across a phase or layout."""
    r = rows[-1] if rows else {}
    if distill.matches(r):
        return distill.summarize(rows)
    alerts = []
    phase, course = _phase(r), _course(r)
    recent = []
    for row in reversed(rows[-50:]):
        if _phase(row) != phase:
            break
        recent.append(row)
    sps = _median(_sps(row) for row in recent[:25])
    seconds = _median(row.get("elapsed_s") for row in recent[:25])
    # Only flag a sustained decline between two full groups with the same setup.
    config = (
        "seed",
        "toys",
        "num_envs",
        "rollout",
        "wm_batch",
        "configured_imagination_batch",
        "configured_microbatch",
        "net_precision",
        "actor_graph",
    )
    if len(recent) == 50 and all(all(x.get(k) == r.get(k) for k in config) for x in recent):
        speeds = [_sps(x) for x in recent]
        if all(_number(s) and s >= 0 for s in speeds):
            before = median(speeds[25:])
            if before > 0 and sps is not None and sps < before * 0.7:
                alerts.append(f"近 25 轮吞吐中位数较前 25 轮下降 {1 - sps / before:.0%}")
    bad = [k for k, v in r.items() if isinstance(v, float) and not math.isfinite(v)]
    if bad:
        alerts.append("检测到非有限数值 " + "、".join(bad[:3])[:70])
    if any(_number(r.get(k)) and not 0 <= r[k] <= 1 for k in _RATES):
        alerts.append("课程比例超出 0 到 1，请核对日志单位")
    if r.get("block_decision") == "demote" or r.get("strict_decision") == "demote":
        cause = {"high_impact": "碰撞过重", "low_goal": "到达率偏低"}.get(str(r.get("block_demotion_reason")))
        alerts.append("本窗课程降级" + ("，" + cause if cause else ""))
    window, timings = _evidence(rows, course)
    return dict(
        phase=phase,
        course=course,
        sps=sps,
        seconds=seconds,
        graph=_graph(rows or [{}], alerts),
        summary=_describe(r, phase, course, recent)[:100],
        alerts=alerts,
        window=window,
        timings=timings,
    )
