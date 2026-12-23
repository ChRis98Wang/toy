"""Short diagnostic lines from one contiguous layout. Never emit free-form log values."""

from statistics import fmean, median

from .pace import SETTINGS
from .insights import _course, _number, _phase

_SEGMENT = (*SETTINGS,
    "stage",
    "toys",
    "seed",
    "training_phase",
    "contact_course",
    "gait",
    "reward_profile",
    "dr_profile",
    "waypoint_mode",
    "wheel_wm_version",
    "gait_reward_version",
    "continue_on_contact",
    "toy_limit_n",
    "num_envs",
    "rollout",
    "action_contract",
    "actor_lr",
    "toy_risk",
    "risk_feedback",
    "event_weight",
    "deadline_weight",
    "hard_hit_weight",
    "start_line_probability",
    "source",
    "runner",
)
_FEET = ("FL", "FR", "RL", "RR")


def _tail(rows):
    latest = rows[-1]
    same = [latest]
    for r in reversed(rows[-50:-1]):
        if _course(r) != _course(latest) or _phase(r) != _phase(latest):
            break
        if any(r.get(k) != latest.get(k) for k in _SEGMENT):
            break
        if r.get("block_decision") in ("promote", "hold", "demote") or r.get(
            "strict_decision"
        ) in ("promote", "hold", "demote"):
            break
        same.append(r)
    return same


def _valid(x):
    return _number(x) and abs(x) <= 1e30


def _count(x):
    return _number(x) and 0 <= x < 2**53 and int(x) == x


def _rate(x):
    return _number(x) and 0 <= x <= 1


def _scalar(rows, key, label, *, fmt=".3g", unit="", scale=1):
    valid = _rate if fmt.endswith("%") else _valid
    values = [r[key] for r in rows if valid(r.get(key))]
    return f"{label} {median(values) * scale:{fmt}}{unit}" if values else ""


def _sum(rows, key, label):
    values = [int(r[key]) for r in rows if _count(r.get(key))]
    coverage = f"({len(values)}轮)" if len(values) < len(rows) else ""
    return f"{label} {sum(values)}{coverage}" if values else ""


def _vector(rows, key, label, *, total=False, wheel=False, cm=False):
    legs = _FEET[2:] if wheel else _FEET
    group = "Wheel" if wheel else "Gait"
    valid = _count if total else _valid if cm else _rate
    values = []
    for i, leg in enumerate(legs):
        samples = []
        for r in rows:
            vector = r.get(key)
            if isinstance(vector, (list, tuple)) and len(vector) == len(legs):
                x = vector[i]
            else:
                x = r.get(f"{key}/{leg}", r.get(f"Toy/{group}/{key}/{leg}"))
            if valid(x):
                samples.append(x)
        if not samples:
            values.append("—")
        elif total:
            values.append(str(sum(map(int, samples))))
        elif cm:
            values.append(f"{median(samples):.1f}")
        elif wheel:
            # An infrequent collision can disappear completely in a median.
            values.append(f"{fmean(samples):.3%}")
        else:
            values.append(f"{median(samples):.0%}")
    return label + " " + "/".join(values) if any(s != "—" for s in values) else ""


def _landing(rows):
    # Only precision/overlap/toy rates have field_landings as denominator.
    # Positional error is measured on a smaller set with a valid target.
    measured = [r for r in rows if _count(r.get("field_landings"))]
    total = sum(int(r["field_landings"]) for r in measured)
    parts = [_sum(rows, "field_landings", "场内落足")]
    for key, label in (
        ("field_precise_rate", "5cm精准"),
        ("field_precise_1cm_rate", "1cm精准"),
        ("field_toy_rate", "踩玩具"),
        ("field_landing_overlap_rate", "落点重叠"),
    ):
        if not measured:
            parts.append(_scalar(rows, key, label + "中位", fmt=".2%"))
            continue
        pairs = [(r["field_landings"], r[key]) for r in measured if _rate(r.get(key))]
        n = sum(k for k, _ in pairs)
        if n:
            pooled = sum(k * rate for k, rate in pairs) / n
            coverage = f"({int(n)}次)" if n != total else ""
            parts.append(f"{label} {pooled:.2%}{coverage}")
    valid = [r for r in measured if r["field_landings"] > 0] if measured else rows
    parts.append(_scalar(valid, "field_target_error_cm", "有效目标误差中位", unit="cm"))
    return parts


def _risk(rows):
    # Both heads report one prediction and one label per control step, not per episode.
    pairs = [
        r
        for r in rows
        if _rate(r.get("real_toy_rate")) and _rate(r.get("predicted_toy_rate"))
    ]
    if not pairs:
        return ""
    weighted = all(_count(r.get("steps")) and r["steps"] > 0 for r in pairs)
    weights = [r["steps"] if weighted else 1 for r in pairs]
    actual, predicted = (
        sum(r[key] * w for r, w in zip(pairs, weights)) / sum(weights)
        for key in ("real_toy_rate", "predicted_toy_rate")
    )
    label = "碰撞终止" if _course(rows[0]) == "严格" else "接触"
    return f"单步{label}实测/预测{'均值' if weighted else '轮均'} {actual:.3%}/{predicted:.3%}"


def _waypoints(rows):
    pairs = [
        (r["waypoint_hit_count"], r["waypoint_switches"])
        for r in rows
        if _count(r.get("waypoint_hit_count"))
        and _count(r.get("waypoint_switches"))
        and r["waypoint_hit_count"] <= r["waypoint_switches"]
    ]
    changes = sum(int(n) for _, n in pairs)
    if not changes:
        return ""
    hits = sum(int(h) for h, _ in pairs)
    return f"航点命中/切换 {hits}/{changes}（{hits / changes:.1%}）"


def signals(rows, *, detailed=False) -> list[str]:
    """Summarize at most 50 matching rows up to and including the given endpoint."""
    if not rows:
        return []
    same = _tail(rows)
    result = []

    def line(*values):
        if text := "，".join(filter(None, values)):
            result.append(text)

    def mid(key, label, **kw):
        return _scalar(same, key, label, **kw)

    line(
        mid("net_forward_mps", "净速", unit="m/s")
        or mid("forward_mps", "前速", unit="m/s"),
        mid("pace_mps", "平均指令", unit="m/s"),
        mid("pace_cruise_share", "巡航指令占比", fmt=".1%"),
        mid("route_along_mps", "沿航向", unit="m/s"),
        mid("route_deadline_lag_m", "进度落后", unit="cm", scale=100),
        mid("route_deadline_late_share", "落后比例", fmt=".1%"),
        mid("route_cross_track_m", "横向偏差", unit="cm", scale=100),
        _waypoints(same),
        mid("stall_rate", "停滞", fmt=".1%"),
        mid("reverse_rate", "倒退", fmt=".1%"),
        mid("stance_slip_mps", "支撑滑移", unit="m/s"),
        _sum(same, "falls", "跌倒"),
        _sum(same, "outside", "出界"),
        _sum(same, "target_guard_stops", "目标阻断"),
        _sum(same, "toy_terminations", "碰撞终止")
        if _course(same[0]) == "严格"
        else "",
    )
    line(
        *_landing(same),
        mid("ik_valid_rate", "IK有效", fmt=".1%")
        or mid("plan_valid_rate", "目标有效", fmt=".1%"),
    )
    steps = _vector(same, "completed_steps_per_foot", "完成步", total=True) or _vector(
        same, "per_foot", "触地", total=True
    )
    swing = _vector(same, "swing_unloaded_per_foot", "摆动卸载")
    stance = _vector(same, "stance_loaded_per_foot", "支撑承重")
    line(
        mid("gait_agreement", "步态一致", fmt=".1%"),
        "FL/FR/RL/RR " + "，".join(filter(None, (steps, swing, stance)))
        if steps or swing or stance
        else "",
        mid("stance_loaded_rate", "整体支撑承重", fmt=".1%") if not stance else "",
        mid("swing_unloaded_rate", "整体摆动卸载", fmt=".1%") if not swing else "",
        _vector(same, "wheel_stumble_rate", "RL/RR绊轮率均值", wheel=True),
    )
    # Some model-only iterations report a zero FPM error when they had no valid labels.
    fpm = [
        r for r in same if r.get("fpm_updates") != 0 and r.get("fpm_label_share") != 0
    ]
    line(
        _risk(same),
        mid("risk_brier", "Brier"),
        mid("imagined_contact_risk_cost", "想象风险扣分"),
        mid("imagined_hazard", "想象风险", fmt=".3%"),
        mid("wm_loss", "WM损失"),
        mid("wheel_force_error_n", "轮力误差", unit="N"),
        _scalar(fpm, "fpm_xy_error_m", "FPM误差", unit="cm", scale=100),
    )
    line(
        mid("reward", "总奖励"),
        mid("progress_reward", "前进奖励"),
        mid("deadline_weight", "时限权重"),
        mid("route_deadline_reward", "时限奖励"),
        mid("imagined_deadline_reward", "想象时限奖励"),
        mid("stall_reward", "停滞奖励"),
        mid("toy_collision_cost", "碰撞代价"),
        mid("imagined_toy_cost", "想象碰撞代价"),
        mid("landing_cost", "落点代价"),
        mid("spread_cost", "外张原值"),
        mid("phase_cost", "相位原值"),
        mid("gait_cost_scale", "步态系数"),
        mid("weighted_aux_cost", "加权辅助代价"),
        mid("contact_risk_cost", "接触风险代价"),
    )
    if any(r.get("hard_hit_weight") or "hard_hit_rate" in r for r in same):
        hit = [r for r in same if _count(r.get("hard_risk_samples")) and r["hard_risk_samples"] > 0]
        line(
            mid("hard_hit_weight", "重碰权重"),
            mid("hard_hit_rate", "峰力>60N控制步", fmt=".3%"),
            mid("predicted_hard_hit_rate", "重碰预测率", fmt=".3%"),
            mid("hard_hit_cost", "重碰代价"),
            mid("imagined_hard_hit_cost", "想象重碰代价"),
            mid("hard_risk_mix", "重碰风险混合"),
            mid("hard_risk_brier", "重碰联合Brier"),
            _sum(same, "hard_risk_samples", "接触样本"),
            _scalar(hit, "hard_risk_cond_brier", "有接触时条件Brier"),
        )
    if detailed:
        line(
            mid("step_length_cm", "步长", unit="cm"),
            mid("front_width_p95_cm", "前宽P95", unit="cm"),
            mid("rear_width_p95_cm", "后宽P95", unit="cm"),
            mid("fore_hind_span_p95_cm", "纵距P95", unit="cm"),
            _vector(
                same, "field_target_error_cm_per_foot", "FL/FR/RL/RR误差cm", cm=True
            ),
        )
        line(
            _vector(
                same, "wheel_supported_stumble_rate", "RL/RR承重绊轮率均值", wheel=True
            ),
            mid("wheel_speed_mae_rad_s", "轮速误差", unit="rad/s"),
            mid("wheel_torque_mae_nm", "轮矩误差", unit="N·m"),
            mid("imagined_wheel_cut_share", "轮碰截断", fmt=".3%"),
            mid("wm_dyn", "WM动力学损失"),
            mid("fpm_label_share", "FPM标签", fmt=".1%"),
        )
    if result:
        prefix = "同场" if _number(same[0].get("seed")) else ""
        result[0] = (
            f"{prefix}近{len(same)}轮（逐轮中位、次数合计，另标均值）· " + result[0]
        )
    return result
