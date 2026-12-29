"""FMN supervised runs. Only autonomous episodes count towards the curriculum."""

import math
from collections import deque
from statistics import median

from .probe import _DISTILL_GROUPS, _DISTILL_SCORES, recent_decisions
from . import risk_review

_DR_SNAPSHOT = {
    "dr_physics_full_share": ("物理全强度占比", "%"),
    "dr_floor_mu_min": ("地面摩擦系数最小值", ""),
    "dr_floor_mu_max": ("地面摩擦系数最大值", ""),
    "dr_command_ms_mean": ("平均指令延迟", " ms"),
    "dr_feedback_ms_mean": ("平均反馈延迟", " ms"),
    "dr_vision_heavy_share": ("视觉强档占比", "%"),
    "dr_vision_strength_mean": ("视觉平均强度", "%"),
    "dr_vision_delay_ms_mean": ("相机平均基础延迟（不含抖动）", " ms"),
    "dr_imu_ms_mean": ("IMU 延迟", " ms"),
    "dr_encoder_ms_mean": ("编码器延迟", " ms"),
    "dr_tof_stress_share": ("ToF 额外扰动占比", "%"),
    "dr_tof_age_ms_mean": ("ToF 平均帧龄", " ms"),
    "dr_vision_ramp": ("新重置回合视觉强度上限", "%"),
}
_DR_DOMAINS = {"full": "全强度", "weak": "弱随机"}
_DR_COUNTS = ("episodes", "goals", "gentle_goals")
_SCOPE = ("level", "toys", "teacher_iteration", "teacher_toys", "course_max_toys",
          "dr_profile", "vision_dr", "vision_seed_mode", "curriculum",
          "mixed_variant", "k_inputs", "k_scratch", "lead80_weight", "action_profile", "risk_map_mode", "field_rank",
          "mixed_phase", "adaptive_distill", "mix_g_stage", "student_phase", "risk_field_mode", "contact_cone",
          "gait", "gait_hz", "teacher_speed", "adaptive_speed", "start_mode",
          "mix_v2_dr_stage", "mix_v2_full_exam", "mix_i_full_dr", "mix_i", "profile",
          "motion_stage", "gait_stage", "dr_physics_full_target", "dr_vision_heavy_target",
          "mix_i_ppo_target", "mix_i_greedy_target", *risk_review.CONFIG)
_OUTCOMES = ("goal", "gentle_goal", "clean_goal", "timeout")
_ROLLING = tuple("rolling_" + key + "_rate" for key in _OUTCOMES)
_ARRIVAL = ("arrival_events_only", "arrival_peak_only", "arrival_both")
_LEGS = ("FL", "FR", "RL", "RR")
_TOY_COUNTS = (4, 8, 12, 16, 24, 32, 48, 64, 80)
_STARTS = {"standard": "标准起步", "approach": "预留接近段", "mixed": "混合起步"}
_FUTURE = tuple(f"future_{event}_{field}" for event in ("contact", "hard")
                for field in ("rate", "pred", "brier"))
_LEG_RATES = tuple(f"{key}_{leg}" for key in _FUTURE if not key.endswith("_brier") for leg in _LEGS)

_WARN = tuple(f"warn80_{ms}_{key}" for ms in (120, 200)
              for key in ("recall", "fpr", "onsets", "detected", "quiet", "false"))
_LEAD_COUNTS = ("samples", "positives", "tp", "fp")
_LEAD_RATES = (("recall", "召回率"), ("precision", "精确率"), ("fpr", "误报率"))
_LEAD_LEG_FIELDS = (*_LEAD_COUNTS, *(k for k, _ in _LEAD_RATES))
_LEAD_FIELDS = (*_LEAD_LEG_FIELDS, "brier", "bss", "threshold", "ap")
_LEAD = tuple("lead80_" + k for k in _LEAD_FIELDS) + ("lead80_loss",)
_WIDE = tuple(f"future_{ms}ms_hard_{key}" for ms in (40, 80, 200) for key in ("rate", "pred", "brier"))
CURVES = tuple("""
    mix_i_ppo_fraction mix_i_ppo_goal_rate mix_i_ppo_gentle_goal_rate mix_i_point_draws
    window_goal_rate window_gentle_rate joint_mae_rad joint_rmse_rad teacher_fraction
    student_goal_rate student_clean_goal_rate student_gentle_goal_rate teacher_probability
    learning_rate joint_loss loss odometer_loss risk_brier risk_contact_rate risk_predicted_rate terrain_mae_cm
    swing_mae_rad stance_mae_rad copy_mae_rad student_mae_rad teacher_mae_rad
    student_forward_mps teacher_forward_mps delta_mae_rad delta_loss
    foothold_plan_error_cm foothold_loss foothold_labels
    plan_joint_mae_gain_rad plan_residual_abs_rad plan_locked_error_cm foot_history_share foot_rear_history_share
    risk_field_loss risk_field_brier wheel_field_loss wheel_field_brier wide_risk_loss future_hard_bss
    mix_i_cost_impact_hard mix_i_cost_impact_excess mix_i_cost_rear_contact mix_i_cost_touchdown
    wheel_assembly_hard_rate wheel_hard_rate rear_hard_rate
    foot_correction_abs_rad risk_correction_abs_rad future_risk_loss
    mix_g_extra_demo_episodes landing_observed_count landing_observed_error_cm landing_plan_loss
    mix_g_stage mix_g_gentle_gap mix_g_event_ratio mix_g_peak_gap_n mix_g_assist mix_g_base_beta
    mix_g_goal_rate mix_g_gentle_rate mix_g_teacher_goal_rate mix_g_teacher_gentle_rate
    mix_v2_global_stage mix_v2_graduated mix_v2_verified mix_v2_dr_stage
    mix_v2_landing_count mix_v2_landing_error_cm
    mix_v2_reference_gentle_gap mix_v2_reference_event_ratio mix_v2_reference_peak_gap_n
    candidate_bce candidate_rank_loss candidate_top1_safe_rate candidate_plan_error_cm candidate_count candidate_plan_count
    liftoff_plan_error_cm foot_query_coverage
    fk_touchdown_xy_error_cm fk_touchdown_vz_mae_mps fk_measured_xy_error_cm fk_swing_xyz_error_cm
    fk_pre_xy_error_cm precontact_joint_mae_rad ppo_reward ppo_approx_kl
""".split()) + _ROLLING + _FUTURE + _WARN + _LEAD + _WIDE
CURVES += risk_review.CURVES
FIELDS = set(CURVES) | set(risk_review.CONFIG) | set("""
layout gait_stage gait_weight motion_stage motion_decision gait_decision
dr_physics_full_target dr_vision_heavy_target global_envs global_ppo_samples
    teacher_only student_only steps_per_second steps_per_s elapsed_s physics_graph_replays
    physics_replays_this_iter sample_s update_s terrain_raised_mae_cm terrain_raised_cells
    terrain_loss risk_bce risk_teacher_fraction grad_norm valid_samples student_updates
    teacher_only_iters anneal_iters teacher_demo_lanes demo_fraction swing_weight
    terrain_weight risk_weight numeric_reset excluded_lanes steps rolling_episodes
    vision_seed_mode course_reference_applied course_reference_rejected
    teacher_speed gait gait_hz adaptive_speed stance_duty delta_weight delta_pairs foothold_weight
    k_inputs k_scratch lead80_weight action_profile risk_map_mode risk_field_mode contact_cone imitation_scale
    wheel_assembly_hard_episodes wheel_hard_episodes rear_hard_episodes
    mixed_variant mixed_phase mixed_progress mixed_layout mixed_layout_step mixed_until mixed_start
    foot_read_support_cells foot_read_veto_cells foot_support_share plan_locked_labels
    future_risk_samples future_risk_weight future_risk_steps mix_v2_student_led field_rank
    adaptive_distill student_phase mix_g_next_stage mix_g_decision mix_g_streak support_weight support_bce
    mix_g_student_episodes mix_g_teacher_episodes dr_physics_full_target dr_vision_heavy_target
    start_mode mix_v2_full_exam mix_v2_dr_verified mix_v2_demoted mix_v2_failures
    mix_v2_ppo_ready mix_v2_next_dr_stage mix_v2_landing_pass liftoff_count
    fk_touchdown_count fk_measured_count fk_touchdown_loss fk_swing_loss precontact_steps prehard_steps
    ppo_samples ppo_epochs ppo_kl_stop ppo_policy_loss ppo_value_loss ppo_clip_fraction
""".split()) | {group.split("_")[0] + "_" + k for group in _DISTILL_GROUPS for k in _DISTILL_SCORES}
FIELDS.update(_LEG_RATES)
# Keep each rate's denominators when a filtered latest row is normalized again.
FIELDS.update(f"lead80_{leg.lower()}_{k}" for leg in _LEGS for k in _LEAD_LEG_FIELDS)
FIELDS.update(("mix_i", "mix_i_ppo_target", "mix_i_greedy_target", "mix_i_full_dr"))
FIELDS.update(f"mix_i_{role}_{key}" for role in ("greedy", "ppo") for key in _DISTILL_SCORES)
FIELDS.update(f"mix_v2_stage_{n}" for n in _TOY_COUNTS)
FIELDS.update(_DR_SNAPSHOT)
FIELDS.update(f"dr_{domain}_{k}" for domain in _DR_DOMAINS for k in _DR_COUNTS)
RATES = {
    **dict.fromkeys(_ROLLING, "rolling_episodes"),
    "window_goal_rate": "window_episodes", "window_gentle_rate": "window_episodes",
    **{p + k: p + "episodes" for p in ("student_", "teacher_", "mix_i_ppo_")
       for k in ("goal_rate", "gentle_goal_rate", "clean_goal_rate")},
}
# Curriculum is evaluated across layouts, never deduced from a single rate.
_GATE_DECISIONS = {
    "collect": "收集中", "warmup": "教师预热", "handoff": "进入混合实控",
    "insufficient": "配对回合不足", "fault": "数值故障，清空判定窗",
    "coverage": "等待更高难度布局", "hold": "整窗未达标，维持当前阶段",
    "pass": "通过一窗", "promote": "连过两窗，降低教师接管", "autonomous": "自主阶段",
}
_V2_DECISIONS = {
    **_GATE_DECISIONS, "insufficient": "本图核验或样本不足", "fault": "本图发生数值故障",
    "hold": "本图未达标", "pass": "通过一个布局", "promote": "同档连过两个布局，降低教师接管",
}

DECISIONS = {"hold": "维持", "pass": "通过一窗", "promote": "升级", "complete": "满级达标"}


def matches(r):
    return (r.get("task") == "toys-distill" or isinstance(r.get("student_only"), dict)
            or r.get("mixed_variant") == "K"
            or ("teacher_fraction" in r or "teacher_probability" in r)
            and any(k in r for k in ("joint_mae_rad", "joint_loss", "window_episodes", "student_updates")))


def number(x):
    return (type(x) is int and x.bit_length() < 1024) or (type(x) is float and math.isfinite(x))


def _joint(r):
    return r.get("student_phase") == "joint" or r.get("mix_i") == "mix_i_v1" or number(r.get("mix_i_ppo_target"))


def _role_scores(r, role):
    prefix = f"mix_i_{role}_"
    return {k: r[prefix + k] for k in _DISTILL_SCORES if number(r.get(prefix + k))}


def _normalize_lead80(r, prefix):
    """Only complete same-step counts define the deterministic leg-window rates."""
    counts = [r.get(prefix + k) for k in _LEAD_COUNTS]
    n, pos, tp, fp = counts
    if (not all(number(v) and v >= 0 and int(v) == v for v in counts)
            or tp > pos or fp > n - pos):
        # A partial TensorBoard flush must not carry a rate from another step.
        for k in _LEAD_FIELDS:
            r.pop(prefix + k, None)
        return
    for key, num, den in (("recall", tp, pos), ("fpr", fp, n - pos), ("precision", tp, tp + fp)):
        if den:
            r[prefix + key] = num / den
        else:
            r.pop(prefix + key, None)
    if not pos:
        r.pop(prefix + "ap", None)
    if not pos or pos == n:
        r.pop(prefix + "bss", None)
    if not n:
        r.pop(prefix + "brier", None)


def normalize(r):
    if r.get("rl_finetune") and number(r.get("layout")):
        r.setdefault("mixed_layout", r["layout"])
    if _joint(r):
        # The source log combines both autonomous roles in student_only.
        # Keep the dashboard's policy estimates deterministic even on a partial TB flush.
        r["student_phase"] = "joint"
        greedy = _role_scores(r, "greedy")
        for key in _DISTILL_SCORES:
            r.pop("student_" + key, None)
        # rl_finetune.py writes deterministic results directly into student_only.
        if not r.get("rl_finetune") or not isinstance(r.get("student_only"), dict):
            r["student_only"] = greedy
    for group in _DISTILL_GROUPS:
        scores = r.get(group)
        if isinstance(scores, dict):
            for key in _DISTILL_SCORES & scores.keys():
                r[group.split("_")[0] + "_" + key] = scores[key]
    # FMN logs cumulative steps, unlike a Toy rollout. Never divide by one iteration.
    if number(r.get("steps_per_second")):
        r["steps_per_s"] = r["steps_per_second"]
    if not number(r.get("elapsed_s")) and all(number(r.get(k)) for k in ("sample_s", "update_s")):
        r["elapsed_s"] = r["sample_s"] + r["update_s"]
    if "course_goal_min" in r and "window_episodes" in r:
        # v1 emitted the rates and streak but omitted these two constants.
        r.setdefault("course_window", 2048)
        r.setdefault("course_required_streak", 2)
    # A missing target cannot count as a zero-error imitation.
    if r.get("foothold_labels") == 0:
        r.pop("foothold_plan_error_cm", None)
    if r.get("plan_locked_labels") == 0:
        r.pop("plan_locked_error_cm", None)
    if r.get("delta_pairs") == 0:
        r.pop("delta_mae_rad", None)
    if "lead80_samples" in r or any(k.startswith("lead80_") for k in r):
        _normalize_lead80(r, "lead80_")
        for leg in _LEGS:
            _normalize_lead80(r, f"lead80_{leg.lower()}_")
    for ms in (120, 200):
        prefix = f"warn80_{ms}_"
        for key, num, den in (("recall", "detected", "onsets"), ("fpr", "false", "quiet")):
            n, d = r.get(prefix + num), r.get(prefix + den)
            if number(d):
                if d > 0 and number(n) and 0 <= n <= d:
                    r[prefix + key] = n / d
                else:
                    r.pop(prefix + key, None)
    if r.get("future_risk_samples") == 0:
        for key in (*_FUTURE, *_LEG_RATES, "future_risk_loss"):
            r.pop(key, None)
    rate, brier = r.get("future_hard_rate"), r.get("future_hard_brier")
    if number(rate) and 0 < rate < 1 and number(brier) and 0 <= brier <= 1:
        r["future_hard_bss"] = 1 - brier / (rate * (1 - rate))
    else:
        r.pop("future_hard_bss", None)
    for count, fields in (
        ("fk_touchdown_count", ("fk_touchdown_xy_error_cm", "fk_touchdown_vz_mae_mps", "fk_touchdown_loss")),
        ("fk_measured_count", ("fk_measured_xy_error_cm",)),
        ("landing_observed_count", ("landing_observed_error_cm",)),
        ("mix_v2_landing_count", ("mix_v2_landing_error_cm",)),
        ("candidate_count", ("candidate_bce", "candidate_top1_safe_rate", "foot_query_coverage")),
        ("candidate_plan_count", ("candidate_rank_loss", "candidate_plan_error_cm")),
        ("liftoff_count", ("liftoff_plan_error_cm",)),
        ("precontact_steps", ("precontact_joint_mae_rad", "fk_pre_xy_error_cm")),
        # Warmup may log zeros after clamping an empty exploration denominator.
        ("ppo_samples", ("ppo_reward", "mix_i_cost_impact_hard", "mix_i_cost_impact_excess",
                         "mix_i_cost_rear_contact", "mix_i_cost_touchdown")),
    ):
        if r.get(count) == 0:
            for field in fields:
                r.pop(field, None)
    for role, prefix in (("student", "mix_g_"), ("teacher", "mix_g_teacher_")):
        if r.get(f"mix_g_{role}_episodes") == 0:
            for field in (prefix+"goal_rate", prefix+"gentle_rate", "mix_g_gentle_gap", "mix_g_event_ratio", "mix_g_peak_gap_n"):
                r.pop(field, None)
    # In stage 4 the comparison uses a frozen teacher, with no live teacher
    # episodes on this map. A zero student count still means no comparison.
    if r.get("mix_g_student_episodes") == 0 or r.get("mix_g_stage") != 4:
        for key in ("mix_v2_reference_event_ratio", "mix_v2_reference_peak_gap_n", "mix_v2_reference_gentle_gap"):
            r.pop(key, None)
    # Counts and errors are cumulative within one layout. A rolling result
    # or a stage-3 promotion cannot establish an autonomous landing pass.
    if not _landing_exam(r) or r.get("mix_g_decision") in (None, "collect"):
        r.pop("mix_v2_landing_pass", None)
    return r


def _v2(r):
    return r.get("adaptive_distill") == "adaptive_v2" or number(r.get("mix_v2_global_stage"))


def _landing_exam(r):
    return (_v2(r) and r.get("student_phase") != "ppo" and r.get("mix_g_stage") == 4
            and r.get("teacher_probability") in (None, 0) and r.get("mix_v2_full_exam") == 1)


def _adaptive(r):
    if _joint(r):
        return False
    return _v2(r) or r.get("adaptive_distill") == "adaptive_v1" or number(r.get("mix_g_stage"))


def _phase(r):
    if r.get("rl_finetune"):
        return "RL 直训 · 无教师" if number(r.get("gait_stage")) else "RL 微调 · 无教师"
    if r.get("mixed_phase") == "warmup":
        return "蒸馏预热"
    if _joint(r):
        if r.get("teacher_fraction") == 0 and r.get("imitation_scale") == 0:
            return "学生实控 · PPO · 模仿权重为零"
        return "联合蒸馏 · 教师仅标注" if r.get("teacher_fraction") == 0 else "联合蒸馏 · PPO"
    if r.get("student_phase") == "ppo":
        return "PPO 微调"
    if _adaptive(r) and r.get("teacher_fraction") == 0:
        return "学生实控 · 教师标注"
    actual = r.get("teacher_fraction")
    if actual == 1:
        return "教师示范"
    if actual == 0:
        return "学生自主"
    return "混合采样" if number(actual) and 0 < actual < 1 else "学生蒸馏"


def k_origin(r):
    if r.get("rl_finetune"):
        return ("源学生 #" + fmt(r["source_iteration"])) if number(r.get("source_iteration")) else ""
    if r.get("mixed_variant") == "K" and r.get("k_scratch") in (0, 1):
        return "从零训练" if r["k_scratch"] else "迁移训练"
    return ""


def _course(r):
    if r.get("mixed_variant") == "K":
        name = {
            "full": "Mix K", "lite": "Mix K-Lite", "pure": "Mix K-Pure",
            "space": "Mix K-Space", "lead": "Mix K-Lead", "lead-space": "Mix K-Lead-Space",
            "memory": "Mix K-Memory", "concat": "Mix K-Concat",
            "map-concat": "Mix K-Map-Concat", "wheel-risk": "Mix K-Wheel-Risk",
        }.get(str(r.get("k_inputs")), "Mix K（未记录输入模式）")
        mode = str(r.get("k_inputs") or "未知").title()
        if r.get("parallel_footholds"):
            name = "K-Footholds-V2" if r["parallel_footholds"] == "path_toy_sole_leg_v2" else "K-Footholds-V1"
        elif r.get("action_risk"):
            name = ("Action-Risk-Multistep-" if "multistep" in str(r["action_risk"]) else "Action-Risk-") + mode
        elif r.get("motion_k"):
            name = "K-Motion-" + mode
        return " · ".join(filter(None, (name, k_origin(r))))
    if r.get("rl_finetune"):
        return "Memory-M" if r.get("profile") == "m" else "Mix " + str(r.get("mixed_variant") or "—")
    if _joint(r):
        arch = "Memory M" if r.get("profile") == "m" else r.get("mixed_variant")
        return "Mix I" + (f" · {arch}" if arch else "")
    if r.get("curriculum") == "mixed":
        variant = r.get("mixed_variant")
        if _adaptive(r):
            return ("分档自适应 V2" if _v2(r) else "自适应混合") + (f" · Mix {variant}" if variant else "")
        return f"混合难度 · Mix {variant}" if variant else "混合难度"
    if "window_episodes" in r or "course_goal_min" in r or r.get("curriculum") == "progressive":
        return "学生课程"
    return "固定难度" if r.get("curriculum") == "fixed" else "蒸馏"


def _same_level(rows):
    end = rows[-1]
    recent = []
    for r in reversed(rows[-100:]):
        if (not matches(r) or any(r.get(k) != end.get(k) for k in _SCOPE)
                or recent and recent[-1]["iteration"] != r["iteration"] + 1):
            break
        recent.append(r)
    return recent[::-1]


def _count(scores, key, n):
    value = scores.get(key + "s")
    if not n:
        return 0
    if value is not None:
        return value if number(value) and 0 <= value <= n else None
    rate = scores.get(key + "_rate")
    if number(rate) and 0 <= rate <= 1:
        return n * rate
    return None


def with_rolling(rows):
    """Trailing 100 iterations of autonomous completions, recomputed on tail edits."""
    output = []
    window = deque()
    prev = None
    for row in rows:
        if not matches(row):
            output.append(row)
            prev = None
            continue
        if (prev is None or row["iteration"] != prev["iteration"] + 1
                or any(row.get(k) != prev.get(k) for k in _SCOPE)):
            window.clear()
            total = 0
            sums = [0] * len(_ROLLING)
            missing = [0] * len(_ROLLING)
        prev = row
        scores = row.get("student_only")
        n = scores.get("episodes") if isinstance(scores, dict) else None
        if number(n) and n >= 0:
            counts = tuple(_count(scores, key, n) for key in _OUTCOMES)
        else:
            # A row without a denominator contributes no evidence. Do not
            # treat mixed or teacher-controlled outcomes as student data.
            n, counts = 0, (0,) * len(_ROLLING)
        window.append((n, counts))
        total += n
        for i, value in enumerate(counts):
            missing[i] += value is None
            sums[i] += value or 0
        if len(window) > 100:
            old_n, old_counts = window.popleft()
            total -= old_n
            for i, value in enumerate(old_counts):
                missing[i] -= value is None
                sums[i] -= value or 0
        # Source snapshots may still be in use by concurrent HTTP readers.
        current = dict(row, rolling_episodes=total)
        for i, key in enumerate(_ROLLING):
            current[key] = max(0., min(1., sums[i] / total)) if total and not missing[i] else None
        output.append(current)
    return output


def _aggregate(rows, group):
    """Sum per-rollout counts, never cumulative windows or unweighted percentages."""
    data = [r[group] for r in rows if isinstance(r.get(group), dict)
            and number(r[group].get("episodes")) and r[group]["episodes"] >= 0]
    result = dict(iterations=len(data))
    if not data:
        return result
    n = result["episodes"] = sum(d["episodes"] for d in data)
    if not n:
        return result
    active = [d for d in data if d["episodes"]]
    for k in ("goals", "clean_goals", "gentle_goals", "falls", "outside", "timeouts", "faults", *_ARRIVAL):
        if all(number(d.get(k)) and 0 <= d[k] <= d["episodes"] for d in active):
            result[k] = sum(d[k] for d in active)
    for k in _OUTCOMES:
        values = [_count(d, k, d["episodes"]) for d in active]
        if None not in values:
            result[k + "_rate"] = sum(values) / n
    for k in ("events_per_episode", "mean_peak_n"):
        if k not in result and all(number(d.get(k)) for d in active):
            result[k] = sum(d["episodes"] * d[k] for d in active) / n
    return result


def fmt(x, percent=False):
    if not number(x):
        return "—"
    if percent:
        return f"{x:.2%}" if 0 <= x <= 1 else "—"
    return str(int(x)) if int(x) == x else f"{x:.4g}"


def _values(r, items):
    return "，".join(label + " " + fmt(r[k], label.endswith("率") or k.endswith("_share")
                                     or k in ("teacher_fraction", "lead80_threshold", "lead80_ap") or k in _LEG_RATES)
                     for k, label in items if number(r.get(k)))


def _rates(r):
    return _values(r, (("goal_rate", "到达率"), ("clean_goal_rate", "无碰撞到达率"),
                       ("gentle_goal_rate", "轻碰达标率"), ("timeout_rate", "超时率")))


def _window(r):
    n = r.get("window_episodes")
    if not number(n):
        return ""
    msg = f"学生窗 {n:g}/{fmt(r.get('course_window'))} 回合"
    if n:
        msg += (f" · 到达 {fmt(r.get('window_goal_rate'), True)}"
                f" · 轻碰达标 {fmt(r.get('window_gentle_rate'), True)}")
    return msg


def _median(rows, k):
    values = [r[k] for r in rows if number(r.get(k))]
    return median(values) if values else None


def _teacher_clock(r):
    """The frozen teacher keeps its trained clock while student difficulty changes."""
    if r.get("rl_finetune"):
        return ""
    parts = []
    if r.get("gait") in ("cat-smooth", "trot-precision"):
        parts.append(r["gait"])
    if number(r.get("teacher_speed")):
        parts.append(f"档位 {r['teacher_speed']:.2f} m/s")
    if number(r.get("gait_hz")):
        parts.append(f"步频 {r['gait_hz']:.2f} Hz")
    if number(r.get("stance_duty")):
        parts.append("支撑相 " + fmt(r["stance_duty"], True))
    if r.get("adaptive_speed") in (0, 1):
        parts.append("自适应指令" if r["adaptive_speed"] else "固定指令")
    return "冻结教师 · " + " · ".join(parts) if parts else ""


def summarize(rows):
    last = normalize(dict(rows[-1]))
    recent = _same_level(rows)[-25:]
    n = _aggregate(recent, "student_only")
    text = _window(last) or _rates(n) or "暂无完整的纯学生回合"
    if number(last.get("joint_mae_rad")):
        text += " · 关节 MAE " + fmt(last["joint_mae_rad"]) + " rad"
    replays = last.get("physics_replays_this_iter")
    return dict(distill=True, phase=_phase(last), course=_course(last),
                sps=_median(recent, "steps_per_s"), seconds=_median(recent, "elapsed_s"),
                graph="物理图回放" if number(replays) and replays > 0 else "未见物理图回放",
                summary=text, alerts=["学生窗有数值故障"] if last.get("window_faults") else [],
                window={k: v for k, v in last.items() if k.startswith(("window_", "course_"))},
                timings={k: last[k] for k in ("sample_s", "update_s") if k in last})


def _decision(r):
    if _v2(r) and r.get("mix_v2_demoted"):
        return "本档连续未达标，回退一级"
    if _v2(r) and r.get("mix_g_decision") == "autonomous" and r.get("student_phase") != "ppo":
        if _landing_exam(r):
            return "本档自主满 DR 复核通过" if r.get("mix_v2_landing_pass") else "本档自主满 DR 复核"
        return "本档自主布局达标"
    table = _V2_DECISIONS if _v2(r) else _GATE_DECISIONS
    return table.get(r.get("mix_g_decision"))


def _gate(r):
    if _joint(r):
        scale = r.get("imitation_scale")
        teacher = "模仿权重系数 " + fmt(scale) if number(scale) else "全程保留标注"
        schedule = "蒸馏预热" if r.get("mixed_phase") == "warmup" else "按布局退出教师"
        if r.get("rl_finetune"):
            schedule, teacher = "学生独立训练", "无模仿损失"
        elif number(r.get("motion_stage")):
            schedule = "运动课程阶段 " + fmt(r["motion_stage"])
        return (schedule + " · " + teacher + " · 布局 #" + fmt(r.get("mixed_layout"))
                + " · 确定性目标 " + fmt(r.get("mix_i_greedy_target"), True)
                + " · PPO 探索目标 " + fmt(r.get("mix_i_ppo_target"), True)
                + " · 探索实控 " + fmt(r.get("mix_i_ppo_fraction"), True)), "", None
    if _adaptive(r):
        stage, next_stage = r.get("mix_g_stage"), r.get("mix_g_next_stage")
        parts = [("本档阶段 " if _v2(r) else "自适应阶段 ") + fmt(stage) + "/4"]
        if number(next_stage) and stage != next_stage:
            parts[0] += " → " + fmt(next_stage)
        if number(r.get("mixed_layout")):
            parts.append("布局 #" + fmt(r["mixed_layout"]))
        if r.get("student_phase") == "ppo":
            parts.append("PPO 微调，学生全程实控")
        elif stage == 0:
            parts.append("前 3 个布局由教师示范")
        elif stage == 4:
            parts.append("教师仅提供训练标签")
        else:
            if number(r.get("mix_g_streak")):
                passed = 2 if r.get("mix_g_decision") == "promote" else r["mix_g_streak"]
                parts.append(f"连过 {passed:g}/2 " + ("个布局" if _v2(r) else "窗"))
            parts.append("同档逐图考核" if _v2(r) else "每窗 4 个有效配对布局")
        decision = _decision(r)
        if decision and (stage != 4 or (_v2(r) and r.get("student_phase") != "ppo")):
            parts.append(decision)
        if _v2(r):
            if number(r.get("mix_v2_global_stage")):
                parts.append("九档最低阶段 " + fmt(r["mix_v2_global_stage"]) + "/4")
            if r.get("mix_v2_full_exam"):
                parts.append("满 DR 考核")
            if r.get("mix_v2_ppo_ready"):
                parts.append("已满足 PPO 条件")
        if number(r.get("next_toys")) and r.get("next_toys") != r.get("toys"):
            parts.append("下一轮 " + fmt(r["next_toys"]) + " 个玩具")
        return " · ".join(parts), "", None
    if r.get("curriculum") == "mixed":
        parts = ["按训练进度抽样布局，无逐档晋级门槛"]
        phase = {"early": "前期", "middle": "中期", "late": "后期", "warmup": "预热"}.get(r.get("mixed_phase"))
        if phase:
            parts.append(phase)
        if number(r.get("mixed_progress")):
            parts.append("计划进度 " + fmt(r["mixed_progress"], True))
        if number(r.get("mixed_layout")):
            parts.append("布局 #" + fmt(r["mixed_layout"]))
        if number(r.get("next_toys")) and r["next_toys"] != r.get("toys"):
            parts.append("下一轮 " + fmt(r["next_toys"]) + " 个玩具")
        return " · ".join(parts), "", None
    if _course(r) == "固定难度":
        return "固定难度，未启用升档。新训练省略 --toys 可启用学生课程", "", None
    n, size = r.get("window_episodes"), r.get("course_window")
    if not number(n):
        return "未记录学生课程窗，请核对是否指定了 --toys", "", None
    gaps = []
    for key, label in (("goal", "到达"), ("gentle", "轻碰")):
        rate, limit = r.get("window_" + key + "_rate"), r.get("course_" + key + "_min")
        if n and number(rate) and number(limit) and rate < limit:
            gaps.append(f"{label}差 {(limit-rate)*100:.2f} 个百分点")
    if r.get("window_faults"):
        gaps.append(f"数值故障 {fmt(r['window_faults'])} 次")
    action = r.get("course_decision")
    status = DECISIONS.get(action, "收集中" if action == "collect" or (size and n < size) else "未记录结算结果")
    if action == "promote":
        status += f"到 {fmt(r.get('next_toys'))} 玩具"
    if not n:
        gaps.append("尚无学生自主完成的回合")
    remain, progress = "", None
    if number(size) and size > 0:
        progress = min(1., n / size)
        remain = f"还差 {size-n:g} 个纯学生回合" if n < size else "已收齐"
    return "，".join([status, *gaps]), remain, progress


def _outcomes(scores, title):
    if not scores["iterations"]:
        return title + "未记录逐轮回合统计"
    base = f"{title}近 {scores['iterations']} 轮 · {fmt(scores['episodes'])} 回合"
    if not scores["episodes"]:
        return base + "，暂不计算成功率"
    failed = _values(scores, (("falls", "跌倒"), ("outside", "出界"), ("timeouts", "超时"),
                              ("faults", "数值故障"), ("events_per_episode", "事件/回合"),
                              ("mean_peak_n", "平均峰力 N")))
    arrival = ""
    if (all(k in scores for k in (*_ARRIVAL, "goals", "gentle_goals"))
            and sum(scores[k] for k in _ARRIVAL) == scores["goals"] - scores["gentle_goals"]):
        arrival = "到达未达标（>2 次、>60 N）" + _values(
            scores, zip(_ARRIVAL, ("仅次数超限", "仅峰力超限", "两项均超")))
    return " · ".join(x for x in (base, _rates(scores), failed, arrival) if x)


def _domain_signals(rows):
    """Read the latest active lanes, then pool autonomous completions by physical DR."""
    snapshot = []
    for key, (label, unit) in _DR_SNAPSHOT.items():
        value = rows[-1].get(key)
        if number(value):
            display = fmt(value, True) if unit == "%" else fmt(value) + unit
            snapshot.append(f"{label} {display}")
    if snapshot:
        yield "随机域实测（本轮采样开始时的活跃环境） · " + "，".join(snapshot)

    outcomes = []
    for domain, label in _DR_DOMAINS.items():
        n = goals = gentle = 0
        for row in rows:
            # A partial TB flush may have emitted just the denominator. Do not
            # count the rest of that group as failures or mix in teacher lanes.
            counts = [row.get(f"dr_{domain}_{k}") for k in _DR_COUNTS]
            if not all(number(c) and int(c) == c for c in counts):
                continue
            total, reached, passed = counts
            if 0 <= passed <= reached <= total:
                n += int(total)
                goals += int(reached)
                gentle += int(passed)
        if n:
            outcomes.append(f"{label} {n} 回合，到达率 {goals/n:.2%}，轻碰达标率 {gentle/n:.2%}")
    if outcomes:
        yield f"同档近 {len(rows)} 轮学生自主回合（按物理随机域） · " + " ｜ ".join(outcomes)


def _v2_signals(r):
    progress = []
    if r.get("mix_v2_student_led"):
        progress.append("接管 40% → 20% → 5% → 0%，失败最多加 10 个百分点")
    if r.get("field_rank") == "swept_v1":
        progress.append("每腿 49 点评分与后轮扫掠")
    for key, name in (("mix_v2_graduated", "全自主"), ("mix_v2_verified", "自主满 DR 复核通过")):
        if number(r.get(key)):
            progress.append(f"{name} {fmt(r[key])}/9 档")
    if r.get("student_phase") != "ppo" and r.get("mix_v2_ppo_ready") in (0, 1):
        progress.append("已满足 PPO 条件" if r["mix_v2_ppo_ready"] else "尚未满足 PPO 条件")
    if progress:
        yield "交接进度 · " + "，".join(progress)
    stages = [f"{n} 个→{fmt(r[f'mix_v2_stage_{n}'])}" for n in _TOY_COUNTS if number(r.get(f"mix_v2_stage_{n}"))]
    if stages:
        yield "玩具数与最新阶段 · " + " ｜ ".join(stages)
    current = []
    if isinstance(r.get("start_mode"), str) and r["start_mode"] in _STARTS:
        current.append(_STARTS[r["start_mode"]])
    if number(r.get("mix_v2_dr_stage")):
        dr = "常规随机域阶段 " + fmt(r["mix_v2_dr_stage"])
        if number(r.get("mix_v2_next_dr_stage")) and r["mix_v2_next_dr_stage"] != r["mix_v2_dr_stage"]:
            dr += " → " + fmt(r["mix_v2_next_dr_stage"])
        current.append(dr)
    if r.get("mix_v2_full_exam"):
        current.append("满 DR 考核")
        if r.get("mix_v2_dr_verified") in (0, 1):
            current.append("采样强度已核验" if r["mix_v2_dr_verified"] else "采样强度未核验")
    if number(r.get("mix_v2_failures")) and r.get("student_phase") != "ppo":
        current.append("回退后计数已归零" if r.get("mix_v2_demoted") else
                       "本档连续未达标 " + fmt(r["mix_v2_failures"]) + " 次")
    if current:
        yield "本布局 · " + "，".join(current)
    landing = _values(r, (("mix_v2_landing_count", "有效触地次数"),
                          ("mix_v2_landing_error_cm", "按次加权 XY 偏差 cm")))
    if landing:
        yield "本图累计自主承重触地 · " + landing
    if _landing_exam(r):
        if r.get("mix_g_decision") in (None, "collect"):
            status = "采集中，待整图结算"
        elif not number(r.get("mix_v2_landing_count")):
            status = "整图触地记录缺失，无法确认通过"
        elif r.get("mix_v2_landing_pass") in (0, 1):
            status = "触地项通过" if r["mix_v2_landing_pass"] else "触地项未通过"
        else:
            status = "缺少整图判定，无法确认通过"
        yield ("训练中满 DR 自主复核 · 整图有效承重触地≥256 次，按次加权误差≤5 cm，缺失不计通过"
               f" · {status} · 独立评估需另行运行")


def _adaptive_signals(r):
    if _v2(r):
        yield from _v2_signals(r)
    control = [label + " " + fmt(r[k], True) for k, label in (
        ("mix_g_base_beta", "基础接管"), ("mix_g_assist", "本档额外接管" if _v2(r) else "困难档额外接管"),
        ("dr_physics_full_target", "全物理随机目标"), ("dr_vision_heavy_target", "强视觉随机目标")
    ) if number(r.get(k))]
    if number(r.get("mix_g_extra_demo_episodes")):
        control.append(f"失败后额外示范 {r['mix_g_extra_demo_episodes']:g} 回合")
    if control:
        yield "按整回合分配控制权 · " + "，".join(control)
    outcomes = []
    for role, label, prefix in (("student", "学生", "mix_g_"), ("teacher", "教师", "mix_g_teacher_")):
        n = r.get(f"mix_g_{role}_episodes")
        if number(n):
            item = f"{label} {n:g} 回合"
            if n > 0:
                item += " " + _values(r, ((prefix+"goal_rate", "到达率"), (prefix+"gentle_rate", "轻碰达标率")))
            outcomes.append(item)
    if outcomes:
        yield "本布局累计 · " + " ｜ ".join(outcomes)
    stage = r.get("mix_g_stage")
    frozen = _v2(r) and stage == 4
    prefix = "mix_v2_reference_" if frozen else "mix_g_"
    gaps = []
    if number(r.get(prefix + "gentle_gap")):
        gaps.append(f"轻碰达标率差（教师−学生）{r[prefix + 'gentle_gap'] * 100:+.2f} 个百分点")
    if number(r.get(prefix + "event_ratio")):
        gaps.append("事件比（学生与教师各加 1 次）" + fmt(r[prefix + "event_ratio"]))
    if number(r.get(prefix + "peak_gap_n")):
        gaps.append(f"平均峰力差（学生−教师）{r[prefix + 'peak_gap_n']:+.2f} N")
    if gaps:
        yield ("相对本档冻结教师基准 · " if frozen else "本布局差距 · ") + "，".join(gaps)
    if stage in (1, 2, 3) or (_v2(r) and stage == 4 and r.get("student_phase") != "ppo"):
        goal, gentle, gap, events, peak, level = {
            1: (75, 15, 50, 4, 120, 4), 2: (80, 20, 35, 2.5, 90, 24), 3: (85, 25, 20, 1.8, 60, 48)
        }[min(stage, 3)]
        scope = "本档逐图判定" if _v2(r) else f"整窗及 ≥{level} 玩具子集均须达标"
        baseline = "学生至少 256 回合，沿用该档冻结教师基准" if stage == 4 else "每布局至少学生 256、教师 64 回合"
        yield (f"{scope} · 到达≥{goal}%，轻碰≥{gentle}%，轻碰差≤{gap} 个百分点，"
               f"事件比≤{events}，峰力差≤{peak} N · {baseline}")
    if r.get("future_risk_samples") == 0:
        yield "本轮暂无完整的自主风险标签，跳过前瞻风险统计"


def details(card, rows):
    r = normalize(dict(rows[-1]))
    recent = _same_level(rows)
    student = _aggregate(recent, "student_only")
    teacher = _aggregate(recent, "teacher_only")
    gate, remaining, progress = _gate(r)
    signals = list(_adaptive_signals(r)) if _adaptive(r) else []
    if _joint(r):
        exploration = _aggregate([{"explore": _role_scores(row, "ppo")} for row in recent], "explore")
        signals.append(_outcomes(exploration, "同档 PPO 探索"))
        signals.append("主指标仅统计确定性学生。速度、120 ms 累积风险与随机域分组统计所有学生实控样本。")
    if r.get("ppo_kl_stop") in (0, 1):
        signals.append("本轮 PPO 因 KL 提前停止更新 · " + ("是" if r["ppo_kl_stop"] else "否"))
    speed = _values(r, (("student_forward_mps", "学生实控" if _joint(r) else "纯学生"), ("teacher_forward_mps", "教师实控")))
    if speed:
        signals.append("本轮有效步世界 X 平均速度 m/s · " + speed)
    signals.extend(_domain_signals(recent))
    reference = r.get("course_reference_rejected")
    if reference in ("faults", "zero_gentle_goals"):
        reason = "出现数值故障" if reference == "faults" else "没有轻碰达标回合"
        signals.append(f"同场教师校准未采用，教师评估{reason}，请核对同场表现和随机域")
    elif r.get("course_reference_applied"):
        signals.append("本档采用同场教师评估校准的课程门槛")
    mode = {"layout": "地图独立", "legacy": "旧版连续"}.get(r.get("vision_seed_mode"))
    if mode:
        signals.append(f"相机随机种子 · {mode}")
    if teacher["iterations"] and not (_joint(r) and not teacher.get("episodes")):
        signals.append(_outcomes(teacher, "同档教师控制（独立参照）" if _adaptive(r) else "同档教师控制（不计升档）"))
    paired = [s for s in recent if number(s.get("joint_mae_rad")) and number(s.get("copy_mae_rad"))
              and s["copy_mae_rad"] > 0 and s["joint_mae_rad"] >= 0 and s.get("valid_samples") != 0]
    if paired:
        ratio = median(s["joint_mae_rad"] / s["copy_mae_rad"] for s in paired)
        comparison = f"同档 {len(paired)} 轮关节 MAE / 复制上帧 MAE 的中位数 {ratio:.2%}"
        if any(number(s.get("teacher_fraction")) and s["teacher_fraction"] > 0 for s in paired):
            comparison += "（含示范样本）"
        if ratio >= 1:
            comparison += "，未优于复制上帧，先查动作标签时序和摆腿跟踪"
        signals.append(comparison)
    if student.get("episodes"):
        if student.get("timeouts", 0) > student["episodes"] / 2:
            signals.append("超时超过学生回合的一半，优先检查起步、停滞与摆腿误差")
        elif student.get("outside", 0) > student["episodes"] / 2:
            signals.append("出界超过学生回合的一半，先查航点方向、转弯与里程计漂移")
        elif student.get("falls", 0) > student["episodes"] / 2:
            signals.append("跌倒超过学生回合的一半，先核对动作跟踪、延迟和重置")
        elif student.get("goals", 0) > 0 and "gentle_goals" in student and student["gentle_goals"] < student["goals"] / 2:
            signals.append("过半到达回合未达轻碰标准，检查接触次数与冲击")
    for title, fields in (
        ("动作", (("joint_mae_rad", "关节 MAE rad"), ("joint_rmse_rad", "RMSE rad"),
                 ("swing_mae_rad", "摆动 MAE rad"), ("stance_mae_rad", "支撑 MAE rad"),
                 ("copy_mae_rad", "复制上帧 MAE rad"), ("student_mae_rad", "学生控制 MAE rad"),
                 ("teacher_mae_rad", "教师控制 MAE rad"), ("delta_mae_rad", "动作增量 MAE rad"),
                 ("delta_pairs", "增量样本对"), ("delta_loss", "增量损失"))),
        ("指令 FK（按计划触地时刻）", (("fk_swing_xyz_error_cm", "摆腿 XYZ 误差 cm"),
                         ("fk_touchdown_count", "触地样本"), ("fk_touchdown_xy_error_cm", "触地 XY 误差 cm"),
                         ("fk_touchdown_vz_mae_mps", "垂速 MAE m/s"), ("fk_touchdown_loss", "触地损失"),
                         ("fk_swing_loss", "摆腿损失"), ("landing_plan_loss", "落地计划损失"))),
        ("本轮自主承重触地对教师计划" if _v2(r) else "旧版接触记录对教师计划（非承重触地统计）",
                        (("landing_observed_count", "有效样本"), ("landing_observed_error_cm", "XY 偏差 cm"))),
        ("分足候选", (("candidate_count", "有效样本"), ("candidate_bce", "候选安全 BCE"),
                     ("candidate_rank_loss", "候选排序损失"), ("candidate_top1_safe_rate", "首选候选安全率"),
                     ("candidate_plan_count", "候选计划样本"), ("candidate_plan_error_cm", "候选计划误差 cm"),
                     ("liftoff_count", "起摆样本"), ("liftoff_plan_error_cm", "起摆计划误差 cm"),
                     ("foot_query_coverage", "分足历史证据覆盖率"))),
        ("自主执行后关节 FK 对教师指令（机身系）", (("fk_measured_count", "有效样本"),
                         ("fk_measured_xy_error_cm", "XY 误差 cm"))),
        ("碰撞前跟踪", (("precontact_steps", "接触前步数"), ("prehard_steps", "重碰前步数"),
                         ("precontact_joint_mae_rad", "关节 MAE rad"), ("fk_pre_xy_error_cm", "指令 XY 误差 cm"))),
        ("PPO 探索", (("mix_i_point_draws", "有效起摆采样数"), ("mix_i_cost_impact_hard", "全身重碰代价"),
                      ("mix_i_cost_impact_excess", "超力代价"),
                      ("mix_i_cost_rear_contact", "后轮总成接触代价" if r.get("k_inputs") == "wheel-risk" else "后轮代价"),
                      ("mix_i_cost_touchdown", "触地偏差代价"))),
        ("学生 PPO" if r.get("rl_finetune") else "联合 PPO" if _joint(r) else "PPO 微调", (("ppo_samples", "探索样本" if _joint(r) else "自主样本"), ("ppo_epochs", "更新轮数"), ("ppo_reward", "奖励"),
                       ("ppo_approx_kl", "近似 KL"), ("ppo_policy_loss", "策略损失"), ("ppo_value_loss", "价值损失"))),
        ("摆动足计划辅助头", (("foothold_plan_error_cm", "计划偏移误差 cm"),
                             ("foothold_labels", "有效标签"), ("foothold_loss", "计划损失"))),
        ("摆腿修正", (("plan_residual_abs_rad", "平均绝对修正 rad"),
                      ("plan_locked_error_cm", "锁定计划误差 cm"), ("plan_locked_labels", "锁定计划标签"),
                      ("plan_joint_mae_gain_rad", "同状态关节 MAE 改善 rad（正值更好）"))),
        ("落足记忆", (("foot_read_support_cells", "每步可落足格"),
                      ("foot_read_veto_cells", "每步禁落格"), ("foot_support_share", "有可落点占比"),
                      ("foot_history_share", "历史可落点占比（>150 ms）"),
                      ("foot_rear_history_share", "后方历史可落点占比"),
                      ("foot_correction_abs_rad", "平均绝对修正 rad"))),
        ("学习", (("valid_samples", "有效样本"), ("loss", "总损失"), ("joint_loss", "关节损失"),
                 ("odometer_loss", "里程计损失"), ("grad_norm", "梯度范数"))),
        ("辅助监督", (("support_bce", "落足支持 BCE"), ("terrain_mae_cm", "地形 MAE cm"), ("terrain_raised_mae_cm", "凸起 MAE cm"),
                     ("lead80_loss", "分窗重碰训练损失"),
                     ("risk_bce", "风险 BCE"), ("risk_contact_rate", "实际接触率"),
                     ("risk_predicted_rate", "预测接触率"), ("risk_brier", "Brier"))),
        ("Risk Field", (("risk_field_loss", "损失"), ("risk_field_brier", "Brier"))),
        ("后轮总成风险图（轮胎与轴壳合并）", (("wheel_field_loss", "损失"), ("wheel_field_brier", "Brier"))),
        ("首程重碰（>60 N）", (("wheel_assembly_hard_episodes", "后轮总成回合数"),
                       ("wheel_assembly_hard_rate", "后轮总成重碰率"),
                       ("wheel_hard_episodes", "轮胎回合数"), ("wheel_hard_rate", "轮胎重碰率"),
                       ("rear_hard_episodes", "后腿回合数"), ("rear_hard_rate", "后腿重碰率"))),
        ("末轮确定性学生 · 80 至不足 120 ms 首次重碰（>60 N，120 ms 减 80 ms 累积概率）", (
            ("lead80_threshold", "阈值"), ("lead80_samples", "有效腿窗"), ("lead80_positives", "正例"),
            ("lead80_tp", "命中"), ("lead80_fp", "误报"), ("lead80_recall", "召回率"),
            ("lead80_fpr", "误报率"), ("lead80_precision", "精确率"), ("lead80_ap", "分箱近似 AP"),
            ("lead80_brier", "Brier"), ("lead80_bss", "BSS"))),
        ("[80,120) ms 分足重碰预警", ((f"lead80_{leg.lower()}_{k}", f"{leg} {label}")
                                    for leg in _LEGS for k, label in _LEAD_RATES)),
        *((f"提前 80 ms 重碰预警（恰好 +80 ms，{ms} ms 累积概率，阈值 10%）", [
            (f"warn80_{ms}_{key}", label) for key, label in (
                ("onsets", "突发重碰"), ("detected", "命中"), ("recall", "召回率"),
                ("quiet", "无重碰腿窗"), ("false", "误报"), ("fpr", "误报率"))])
          for ms in (120, 200)),
        ("120 ms 碰撞预测（含当前步，回合结束截断，按腿时刻平均，接触 >0.5 N，重碰 >60 N）", (
            ("future_risk_samples", "有效腿时刻"), ("future_contact_rate", "接触实测率"),
            ("future_contact_pred", "接触预测率"), ("future_contact_brier", "接触 Brier"),
            ("future_hard_rate", "重碰实测率"), ("future_hard_pred", "重碰预测率"),
            ("future_hard_brier", "重碰 Brier"), ("future_hard_bss", "重碰 BSS"),
            ("future_risk_loss", "预测损失"),
            ("risk_correction_abs_rad", "风险修正 rad"))),
        ("120 ms 分足接触", ((f"future_contact_{key}_{leg}", f"{leg} {label}") for leg in _LEGS
                           for key, label in (("rate", "实测"), ("pred", "预测")))),
        ("120 ms 分足重碰", ((f"future_hard_{key}_{leg}", f"{leg} {label}") for leg in _LEGS
                           for key, label in (("rate", "实测"), ("pred", "预测")))),
        ("吞吐", (("steps_per_s", "步/s"), ("sample_s", "采样 s"), ("update_s", "更新 s"),
                 ("physics_replays_this_iter", "物理图回放"))),
    ):
        line = _values(r, fields)
        if line:
            signals.append(title + " · " + line)
    if len(recent) >= 50:
        pairs = []
        for k, label in (("student_forward_mps", "学生 X 前速 m/s"),
                         ("teacher_forward_mps", "教师实控 X 前速 m/s"),
                         ("joint_mae_rad", "关节 MAE rad"), ("swing_mae_rad", "摆动 MAE rad"),
                         ("delta_mae_rad", "动作增量 MAE rad"), ("foothold_plan_error_cm", "计划偏移误差 cm"),
                         ("odometer_loss", "里程计损失"), ("risk_brier", "Brier"),
                         ("teacher_fraction", "教师实控占比")):
            a, b = (_median(chunk, k) for chunk in (recent[-50:-25], recent[-25:]))
            if a is not None and b is not None:
                pairs.append(f"{label} {fmt(a)}→{fmt(b)}")
        if pairs:
            signals.append("同档前25轮→近25轮中位数 · " + "，".join(pairs))
    closed = recent_decisions(card.get("_decisions", []), recent)
    history = [
        f"#{int(x['iteration'])} {fmt(x.get('toys'))}玩具 {fmt(x.get('window_episodes'))}回合"
        f" 到达{fmt(x.get('window_goal_rate'), True)} 轻碰{fmt(x.get('window_gentle_rate'), True)}"
        f" {DECISIONS[x['course_decision']]}"
        for x in closed if x.get("course_decision") in DECISIONS and x["iteration"] <= r["iteration"]
    ]
    if _adaptive(r):
        history = [f"#{x['iteration']} " + (f"{fmt(x.get('toys'))} 玩具 " if _v2(x) else "")
                   + f"阶段 {fmt(x.get('mix_g_stage'))} {_decision(x)}"
                   for x in closed if x.get("mix_g_decision") in _GATE_DECISIONS
                   and _v2(x) == _v2(r)
                   and x.get("mixed_variant") == r.get("mixed_variant") and x["iteration"] <= r["iteration"]]
    trail = "最近结算 · " + " ｜ ".join(history[-3:]) if history else ""
    authority = "教师示范目标" if _joint(r) else "教师接管概率"
    settings = (f"{authority} {fmt(r.get('teacher_probability'), True)}"
                f" · 教师实控 {fmt(r.get('teacher_fraction'), True)}")
    config = _values(r, (("teacher_iteration", "教师轮次"), ("num_envs", "环境"), ("rollout", "步长"),
                         ("teacher_demo_lanes", "示范环境"), ("swing_weight", "摆动权重"),
                         ("delta_weight", "增量权重"), ("foothold_weight", "落足计划权重"),
                         ("risk_weight", "单步风险权重"), ("future_risk_weight", "前瞻风险权重"),
                         ("lead80_weight", "分窗重碰预警权重"),
                         ("future_risk_steps", "风险预测步数"), ("terrain_weight", "地形权重"),
                         ("support_weight", "落足支持权重")))
    if r.get("rl_finetune"):
        settings = "学生 PPO · " + _values(r, (("num_envs", "单卡环境"), ("rollout", "步长")))
    elif config:
        settings += " · " + config
    if number(r.get("learning_rate")):
        settings += " · 实际学习率 " + fmt(r["learning_rate"])
    clock = _teacher_clock(r)
    if clock:
        settings = clock + " · " + settings
    window = _window(r)
    if window:
        streak = r.get("course_streak")
        if r.get("course_decision") in ("promote", "complete"):
            streak = r.get("course_required_streak")
        window += (f" · 门槛 到达≥{fmt(r.get('course_goal_min'), True)} 轻碰≥{fmt(r.get('course_gentle_min'), True)}"
                   f" · 连过 {fmt(streak)}/{fmt(r.get('course_required_streak'))} 窗"
                   f" · 故障 {fmt(r.get('window_faults'))}")
    return dict(strict=False, gate=gate, remaining=remaining, progress=progress,
                review=risk_review.build(card, rows, _aggregate),
                window_line=window, settings=settings, trail=trail, signals=signals,
                student=student, teacher=teacher, episodes=_outcomes(student, "同档确定性学生" if _joint(r) else "同档纯学生"))


def lines(r, d):
    levels = [f"学生当前玩具 {fmt(r.get('toys'))}"]
    for key, label in (("course_max_toys", "学生课程上限"), ("teacher_toys", "教师存档玩具")):
        if number(r.get(key)) and not (key == "teacher_toys" and r.get("rl_finetune")):
            levels.append(f"{label} {fmt(r[key])}")
    task = "学生强化学习" if r.get("rl_finetune") else "学生蒸馏"
    return [f"{task} · {_phase(r)} · {_course(r)} · {' · '.join(levels)} · 种子 {fmt(r.get('seed'))}",
            d["settings"], d["window_line"], " · ".join(filter(None, (d["gate"], d["remaining"]))),
            d["trail"], d["episodes"], *risk_review.lines(d.get("review")), *d["signals"]]
