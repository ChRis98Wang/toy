"""Separate teacher clock, requested speed and measured velocities in Toy C-DR."""

from . import distill
from .insights import _number

# The teacher runner advances the clock on layout boundaries, independently
# of the toy-density vote. Do not infer the clock from measured velocities.
_CLOCKS = {"trot-precision": (0.6, 0.8, 1.0),
           "cat-smooth": (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)}
SETTINGS = ("teacher_speed", "teacher_speed_cap", "speed_start_mps",
            "speed_start_layout", "speed_ramp_windows", "adaptive_speed",
            "precision_weight", "gait_hz", "stance_duty", "toy_shapes",
            "fan_fov_deg", "finish_lead_m")


def _speed(row, key):
    value = row.get(key)
    return round(value, 5) if _number(value) and 0 < value < 100 else None


def _count(value):
    if _number(value) and 0 <= value < 10**10 and int(value) == value:
        return int(value)


def pace(row):
    """Describe this exact snapshot. Never look at later rows or assume run defaults."""
    if distill.matches(row):
        return {}
    if not any(k in row for k in ("teacher_speed", "teacher_speed_cap", "pace_mps",
                                  "next_teacher_speed", "speed_ramp_windows")):
        return {}
    current = _speed(row, "teacher_speed")
    cap = _speed(row, "teacher_speed_cap")
    start = _speed(row, "speed_start_mps")
    ramp = _count(row.get("speed_ramp_windows"))
    announced = _speed(row, "next_teacher_speed")
    mode = row.get("adaptive_speed")
    mode = "自适应" if mode in (True, 1) else "固定指令" if mode in (False, 0) else ""
    out = dict(current=current, cap=cap, start=start, windows=ramp, mode=mode,
               announced=announced, stages=[], remaining=None, note="升速进度未记录")
    if announced is not None:
        out["note"] = f"下窗切换至 {announced:.2f} m/s"
    elif current is not None and cap == current:
        out["note"] = "已到上限" if ramp != 0 else "固定档位"
    elif ramp == 0:
        out["note"] = "不分档升速"
    elif ramp:
        out["note"] = f"每 {ramp} 个布局升一档"

    gait = row.get("gait")
    clocks = _CLOCKS.get(gait, ()) if isinstance(gait, str) else ()
    if start not in clocks or current not in clocks or cap not in clocks or not start <= current <= cap:
        return out
    if ramp == 0:
        if current == cap:
            out["stages"] = [cap]
        return out
    if ramp is None:
        return out
    stages = out["stages"] = list(clocks[clocks.index(start):clocks.index(cap) + 1])
    seed, first = _count(row.get("seed")), _count(row.get("speed_start_layout"))
    if current == cap or announced is not None or seed is None or first is None:
        return out
    elapsed = seed - 2000 - first
    if elapsed < 0 or elapsed // ramp != stages.index(current):
        return out
    if row.get("block_decision") == "warmup" or row.get("training_phase") == "model_warmup":
        out["note"] = "预热不计入升速布局"
        return out
    closed = row.get("block_decision") in ("promote", "demote", "hold")
    left = ramp - elapsed % ramp - int(closed)
    if left > 0:
        nxt = stages[stages.index(current) + 1]
        out["remaining"] = left
        out["note"] = f"再完成 {left} 个布局升至 {nxt:.2f} m/s" + ("" if closed else "（含本窗）")
    else:
        out["note"] = "本窗已结算，待确认新档"
    return out


def lines(row):
    p = pace(row)
    if not p:
        return []
    def speed(key):
        return f"{p[key]:.2f}" if p[key] is not None else "—"
    settings = [f"速度课程 · 当前档 {speed('current')} / 上限 {speed('cap')} m/s",
                p["mode"], p["note"]]
    if p["stages"]:
        settings.append("档位 " + " → ".join(f"{v:.2f}" for v in p["stages"]))
    if p["windows"] and "每 " not in p["note"]:
        settings.append(f"每 {p['windows']} 个布局升一档")
    if _number(row.get("gait_hz")):
        settings.append(f"步频 {row['gait_hz']:.2f} Hz")
    if _number(row.get("stance_duty")):
        settings.append(f"支撑相 {row['stance_duty']:.1%}")
    observed = []
    for k, label in (("pace_mps", "平均指令"), ("route_along_mps", "沿航向实速"),
                     ("forward_mps", "X 前速"), ("route_progress_mps", "航点接近速度")):
        if _number(row.get(k)):
            observed.append(f"{label} {row[k]:.3f}")
    result = [" · ".join(filter(None, settings))]
    if observed:
        result.append("本轮速度 m/s · " + "，".join(observed))
    if _number(row.get("pace_cruise_share")):
        result.append(f"巡航指令占比 {row['pace_cruise_share']:.1%}（指令达到当前档的 98% 及以上）")
    return result
