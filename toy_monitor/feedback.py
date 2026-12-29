"""Plain-text snapshots for comparing reward changes. Never export raw log text."""

import re
from statistics import median

from . import distill, pace
from .episode_stats import episode_line
from .gates import gates
from .insights import _course, _graph, _number, _phase, _sps
from .signals import _tail, signals

_STATES = {
    "live": "更新中",
    "finished": "完成",
    "stale": "更新停滞",
    "waiting": "等待数据",
    "error": "报错",
    "offline": "离线",
    "history": "指定轮次",
}
_DECISIONS = {
    "collect": "收集中",
    "hold": "维持",
    "promote": "升级",
    "demote": "降级",
    "warmup": "预热",
}
_GATES = dict(
    goal_rate="到达率不足",
    gentle_rate="轻碰达标率不足",
    mean_events="事件数超限",
    mean_peak="峰值力超限",
    no_episodes="无完整回合",
    **{"pass": "通过"},
)
_SETUP = [
    *pace.SETTINGS,
    "risk_feedback",
    "toy_risk",
    "event_weight",
    "deadline_weight",
    "hard_hit_weight",
    "start_line_probability",
    "source",
    "runner",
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
    "wm_batch",
    "configured_imagination_batch",
    "configured_microbatch",
    "net_precision",
    "actor_graph",
    "bptt_steps",
    "wm_window",
    "imagination_batch",
    "imagination_microbatch",
    "action_contract",
    "actor_input_dim",
]
_METRICS = {
    "奖励": (
        "reward 总",
        "progress_reward 前进",
        "survival_reward 生存",
        "stall_reward 停滞",
        "clock_reward 时钟",
        "touchdown_reward 落地",
        "precision_reward 精准落足",
        "swing_forward_reward 摆动",
        "push_reward 蹬地",
    ),
    "代价": (
        "spread_cost 外张",
        "weighted_aux_cost 加权辅助",
        "phase_cost 相位",
        "landing_cost 落点",
        "toy_collision_cost 碰撞",
        "contact_risk_cost 接触风险",
        "wheel_stumble_cost 绊轮",
        "approach_cost 接近",
    ),
    "运动": (
        "net_forward_mps 净速m/s",
        "forward_mps X前速m/s",
        "route_along_mps 沿航向m/s",
        "pace_mps 平均指令m/s",
        "stall_rate 停滞",
        "reverse_rate 倒退",
        "gait_agreement 步态一致",
        "stance_slip_mps 滑移m/s",
        "stance_loaded_rate 支撑承重",
        "swing_unloaded_rate 摆动卸载",
        "mean_episode_length 回合长度",
    ),
    "落脚": (
        "field_target_error_cm 偏差cm",
        "field_precise_rate 精准率",
        "field_toy_rate 踩玩具",
        "front_width_p95_cm 前宽P95cm",
        "rear_width_p95_cm 后宽P95cm",
        "fore_hind_span_p95_cm 纵距P95cm",
    ),
    "学习": (
        "wm_loss WM",
        "wm_dyn 动力学",
        "fpm_xy_error_m FPM误差m",
        "wheel_force_error_n 轮力误差N",
        "policy_grad 策略梯度",
        "critic_loss 价值损失",
        "steps_per_s 步/s",
        "elapsed_s 秒/轮",
    ),
}
_ALIASES = {
    "reward": ("Train/mean_reward", "Train/reward", "mean_reward", "episode_reward"),
    "steps_per_s": ("Perf/total_fps",),
    "elapsed_s": ("Perf/iteration_time",),
    "mean_episode_length": ("Train/mean_episode_length",),
    "critic_loss": ("Loss/value_function",),
}


def _label(value):
    # Only the two display labels and short profile names can contribute free text.
    if not isinstance(value, str) or not re.fullmatch(
        r"[\w .·+()（）#—-]{1,80}", value
    ):
        return "—"
    if re.search(
        r"(?i)token|password|secret|bearer|api[_-]?key|gh[pousr]_|github_pat_|\bsk-|[a-z0-9]{32}",
        value,
    ):
        return "—"
    return value.strip() or "—"


def _fmt(x, rate=False):
    if not _number(x):
        return "—"
    if rate:
        return f"{x:.2%}" if 0 <= x <= 1 else "—"
    if abs(x) < 1e12 and int(x) == x:
        return str(int(x))
    return f"{x:.4g}"


def _snapshot(row, strict):
    prefix = "strict_" if strict else "block_"
    n = row.get(prefix + "episodes")
    if n == 0 and _number(n):
        return "无完整回合"
    count = _fmt(n) if _number(n) and n > 0 else "未知"
    state = _DECISIONS.get(str(row.get(prefix + "decision")), "")
    if strict:
        size = row.get("strict_window")
        if _number(size):
            count += "/" + _fmt(size)
        scores = "严格到达 " + _fmt(row.get("strict_success_rate"), True)
    else:
        scores = "，".join(
            label + " " + _fmt(row.get("block_" + k), k.endswith("_rate"))
            for k, label in (
                ("goal_rate", "到达"),
                ("clean_goal_rate", "无碰撞到达"),
                ("gentle_goal_rate", "轻碰达标"),
                ("mean_toy_events", "事件/回合"),
                ("mean_peak_force_n", "平均峰力N"),
            )
        )
        gate = _GATES.get(str(row.get("block_gate_result")))
        if gate:
            scores += "，门槛检查 " + gate
    return f"{count} 回合 {state} · {scores}"


def _same_setup(row, latest):
    return (
        _phase(row) == _phase(latest)
        and _course(row) == _course(latest)
        and all(row.get(k) == latest.get(k) for k in _SETUP)
    )


def _course_lines(rows):
    """Window counters are cumulative. Compare snapshots, never pool their rates."""
    r = rows[-1]
    course = _course(r)
    if course == "—":
        return ["无课程窗口数据"]
    strict = course == "严格"
    prefix = "strict_" if strict else "block_"
    counter = prefix + "episodes"
    lines = ["当前窗 " + _snapshot(r, strict)]
    empty = not _number(r.get(counter)) or r[counter] <= 0
    if not strict:
        checks = []
        for key, label in (
            ("block_required_gentle_rate", "轻碰达标率下限"),
            ("block_mean_events_limit", "事件上限"),
            ("block_mean_peak_limit_n", "平均峰力上限N"),
        ):
            if _number(r.get(key)):
                checks.append(label + " " + _fmt(r[key], key.endswith("_rate")))
        if _number(r.get("block_elapsed_s")) and _number(r.get("block_min_seconds")):
            checks.append(
                f"已收集 {_fmt(r['block_elapsed_s'])}/{_fmt(r['block_min_seconds'])}秒"
            )
        if checks:
            lines.append("，".join(checks))
    reference = None
    transition = None
    comparable = True
    for i in range(len(rows) - 1, -1, -1):
        old = rows[i]
        if comparable and not empty and not reference:
            comparable = _same_setup(old, r)
        if _course(old) != course:
            continue
        action = old.get(prefix + "decision")
        if not transition and action in ("promote", "demote"):
            transition = f"最近调档 #{_fmt(old.get('iteration'))} {_DECISIONS[action]}，玩具 {_fmt(old.get('toys'))}→{_fmt(old.get(prefix + 'next_toys'))}"
        if i == len(rows) - 1:
            continue
        eligible = empty or (comparable and action in ("hold", "promote", "demote"))
        if (
            eligible
            and not reference
            and _number(old.get(counter))
            and old[counter] > 0
        ):
            label = "最近非空窗" if empty else "上一结算窗"
            reference = (
                f"{label} #{_fmt(old.get('iteration'))} 玩具 {_fmt(old.get('toys'))} "
                f"种子 {_fmt(old.get('seed'))} · {_snapshot(old, strict)}"
            )
        if transition and (reference or (not empty and not comparable)):
            break
    if reference:
        lines.append(reference)
    if transition:
        lines.append(transition)
    return lines


def valid_sample(row, key):
    if key == "fpm_xy_error_m":
        return row.get("fpm_updates") != 0 and row.get("fpm_label_share") != 0
    if key in (
        "field_target_error_cm",
        "field_precise_rate",
        "field_precise_1cm_rate",
        "field_toy_rate",
        "field_landing_overlap_rate",
    ):
        return row.get("field_landings") != 0
    return True


def _scalar(row, key):
    if not valid_sample(row, key):
        return None
    x = _sps(row) if key == "steps_per_s" else row.get(key)
    if _number(x):
        return x
    return next((row[k] for k in _ALIASES.get(key, ()) if _number(row.get(k))), None)


def _current(row):
    parts = []
    for key, label in (
        ("reward", "奖励"),
        ("forward_mps", "X前速m/s") if not _number(row.get("net_forward_mps")) and _number(row.get("forward_mps"))
        else ("net_forward_mps", "净速m/s"),
        ("field_target_error_cm", "落点偏差cm"),
        ("wm_loss", "WM损失"),
    ):
        x = _scalar(row, key)
        parts.append(label + " " + (str(x) if x is not None else "—"))
    if _number(row.get("success_rate")):
        parts.append("成功率 " + _fmt(row["success_rate"], True))
    result = "本轮 · " + "，".join(parts)
    terms = []
    for group in ("奖励", "代价"):
        for spec in _METRICS[group]:
            key, label = spec.split()
            if key != "reward" and _number(row.get(key)):
                terms.append(
                    label
                    + ("代价" if group == "代价" else "奖励")
                    + " "
                    + _fmt(row[key])
                )
    if terms:
        result += "\n本轮分项 · " + "，".join(terms)
    return result


def _stat(window, key):
    rate = key.endswith("_rate") or key == "gait_agreement"
    values = []
    for row in window:
        x = _scalar(row, key)
        if _number(x) and (not rate or 0 <= x <= 1):
            values.append(x)
    if values:
        mid = median(values)
        result = (
            f"{mid:.0f}" if key == "steps_per_s" and mid < 1e10 else _fmt(mid, rate)
        )
        return result if len(values) == len(window) else f"{result}({len(values)}条)"
    return "—"


def _trends(same):
    latest = same[:25]
    previous = same[25:] if len(same) == 50 else []
    heading = "前25条→近25条" if previous else f"近{len(latest)}条"
    lines = []
    for name, specs in _METRICS.items():
        parts = []
        for spec in specs:
            key, label = spec.split()
            now = _stat(latest, key)
            before = _stat(previous, key) if previous else "—"
            if now != "—" or before != "—":
                parts.append(label + " " + (before + "→" if previous else "") + now)
        if parts:
            lines.append(name + " · " + "，".join(parts))
    return (
        [f"{heading}中位数（按已知配置分段，— 表示缺失）", *lines]
        if lines
        else ["缺少有效训练指标"]
    )


def _feet(r):
    parts = []
    for key, label in (
        ("completed_steps_per_foot", "完成步数"),
        ("swing_unloaded_per_foot", "摆动卸载"),
        ("stance_loaded_per_foot", "支撑承重"),
        ("field_target_error_cm_per_foot", "落点偏差cm"),
    ):
        values = r.get(key)
        if not isinstance(values, (list, tuple)) or len(values) != 4:
            values = [
                r.get(key + "/" + leg, r.get("Toy/Gait/" + key + "/" + leg))
                for leg in ("FL", "FR", "RL", "RR")
            ]
        if any(_number(x) for x in values):
            parts.append(
                label + " " + "/".join(_fmt(x, "loaded" in key) for x in values)
            )
    return "本轮 FL/FR/RL/RR · " + "，".join(parts) if parts else ""


def _details(card, rows):
    result = gates(card, rows)
    same = _tail(rows) if rows else []
    result["episodes"] = episode_line(same[::-1])
    result["signals"] = signals(rows, detailed=True)
    row = rows[-1] if rows else {}
    settings = []
    for key, label in (
        ("risk_feedback", "风险反馈"),
        ("toy_risk", "风险模式"),
        ("event_weight", "事件权重"),
        ("effective_event_weight", "生效权重"),
        ("deadline_weight", "时限权重"),
        ("hard_hit_weight", "重碰权重"),
        ("precision_weight", "精准落足权重"),
        ("fan_fov_deg", "扇形角度°"),
        ("finish_lead_m", "末点前移m"),
        ("init_iteration", "迁移源轮次"),
        ("contact_cost_scale", "接触系数"),
        ("risk_mix", "风险混合"),
        ("applied_start_line_probability", "起点采样"),
        ("actor_lr", "策略学习率"),
        ("extend_iteration", "续训起点"),
    ):
        x = row.get(key)
        if _number(x):
            settings.append(label + " " + _fmt(x, key.endswith("probability")))
        elif key in ("risk_feedback", "toy_risk") and x in (
            "shadow",
            "on",
            "off",
            "expected",
        ):
            settings.append(label + " " + x)
    result["settings"] = "，".join(settings)
    return result


def diagnosis(card, rows):
    """The board, summary and point-in-time inspector use the same evidence."""
    row = rows[-1] if rows else {}
    header = f"{_label(card.get('name'))} · {_label(card.get('host'))} · {_STATES.get(card['state'], '待确认')}"
    if card.get("active"):
        header += " · " + card["allocation"]["message"]
        if card.get("sharing"):
            header += " · 共卡"
    nums = [f"#{_fmt(row.get('iteration'))}"]
    for key, label in (
        ("toys", "玩具"),
        ("seed", "种子"),
        ("imagination_batch", "想象"),
        ("imagination_microbatch", "微批"),
    ):
        if _number(row.get(key)):
            nums.append(label + " " + _fmt(row[key]))
    if _number(card.get("sps")):
        nums.append(f"{card['sps']:,.0f} 步/s")
    if _number(card.get("saved")):
        nums.append("已保存 #" + _fmt(card["saved"]))
    if "actor_graph" in row:
        nums.append("CUDA 图" + card["graph"])
    if distill.matches(row):
        d = distill.details(card, rows)
        step = nums[0] + (" · 已保存 #" + _fmt(card["saved"]) if _number(card.get("saved")) else "")
        d["brief"] = "\n".join(filter(None, [header, step, *distill.lines(row, d)]))
        return d
    d = _details(card, rows)
    if _phase(row) != "—":
        nums.append(_phase(row))
    window = _snapshot(row, d["strict"]) if _course(row) != "—" else ""
    tests = []
    if (
        not d["strict"]
        and _number(row.get("block_episodes"))
        and row["block_episodes"] > 0
    ):
        for field, label, suffix in (
            ("block_required_gentle_rate", "轻碰≥", ""),
            ("block_mean_events_limit", "场均次数≤", "次"),
            ("block_mean_peak_limit_n", "平均峰力≤", "N"),
        ):
            if _number(row.get(field)):
                tests.append(label + _fmt(row[field], field.endswith("rate")) + suffix)
        if _number(row.get("block_events_per_net_m")):
            window += "，每净米事件 " + _fmt(row["block_events_per_net_m"])
    gate = d["gate"]
    if d["remaining"] and not d["strict"] and d["remaining"] != "已结算":
        gate = " · ".join((gate, d["remaining"]))
    if tests:
        gate += " · 本档 " + "，".join(tests)
    if (
        d["strict"]
        and d["remaining"]
        and "余下" not in gate
        and d["remaining"] not in ("已收齐", "已结算")
    ):
        gate += " · " + d["remaining"]
    evidence = [*pace.lines(row), gate, d["trail"], d["settings"], d["episodes"]]
    if (
        not d["episodes"]
        and _course(row) in ("接触", "渐进")
        and _number(row.get("block_episodes"))
        and row["block_episodes"] > 0
    ):
        evidence.append("无匹配逐回合数据，无法区分超次、超力和未到达原因")
    lines = [header, " · ".join(nums), window, *evidence, *d["signals"]]
    if not rows:
        lines = [header, "等待训练记录"]
    elif not window and not d["signals"]:
        lines.append(_current(row))
    d["brief"] = "\n".join(x for x in lines if x)
    return d


def _experiment(card, row):
    """Use the same path-free identity in text and CSV, even for duplicate run names."""
    run_id = card.get("id")
    result = {
        "实验 ID": run_id if isinstance(run_id, str) and re.fullmatch(r"[0-9a-f]{20}", run_id) else None,
        "日志格式": card.get("input") if card.get("input") in ("TensorBoard", "Toy JSONL") else None,
    }
    for label, key in (
        ("Lab 任务", "lab_task"), ("课程类型", "curriculum"), ("混采变体", "mixed_variant"),
        ("模型规格", "profile"), ("动作模式", "action_profile"), ("K 输入", "k_inputs"),
        ("梯度", "risk_grad_mode"), ("风险目标", "risk_field_target"),
        ("落足记忆版本", "landing_memory"), ("地图", "risk_map_mode"), ("风险图模式", "risk_field_mode"), ("扫掠评分", "field_rank"),
        ("步态", "gait"), ("奖励配置", "reward_profile"), ("DR", "dr_profile"),
        ("视觉 DR", "vision_dr"), ("目标模式", "waypoint_mode"), ("起步模式", "start_mode"),
        ("玩具形状", "toy_shapes"), ("接触锥", "contact_cone"), ("风险模式", "toy_risk"),
    ):
        value = _label(row.get(key))
        result[label] = value if value != "—" else None
    return result


def feedback_text(card, rows, details=None) -> str:
    """Export one run using observed devices and a contiguous, comparable tail."""
    observed = (card.get("allocation") or {}).get("observed") or []
    gpu = ",".join(str(i) for i in observed if type(i) is int and i >= 0) or "未核实"
    state = _STATES.get(str(card.get("state")), "状态未知")
    group = "当前" if card.get("active", card.get("state") == "live") else "历史"
    title = f"【{group} · {state}】{_label(card.get('host'))} · GPU {gpu} · {_label(card.get('name'))}"
    r = rows[-1] if rows else {}
    progress = f"日志 #{_fmt(r.get('iteration'))} · 保存 #{_fmt(card.get('saved'))}"
    if card.get("state") == "history":
        title = f"【历史 · 指定轮次】{_label(card.get('host'))} · {_label(card.get('name'))}"
        progress = f"日志 #{_fmt(r.get('iteration'))}"
    identity = " · ".join(f"{key} {value}" for key, value in _experiment(card, r).items() if value)
    if not rows:
        return "\n".join(filter(None, (title, progress, identity, "暂无训练记录")))
    if distill.matches(r):
        d = details or distill.details(card, rows)
        if not _number(card.get("saved")):
            progress = f"日志 #{_fmt(r.get('iteration'))}" + (" · 保存轮次未记录" if card.get("state") != "history" else "")
        return "\n".join(filter(None, [title, progress, identity, *distill.lines(r, d)]))
    if _number(r.get("policy_iteration")):
        progress += f" · 策略 #{_fmt(r['policy_iteration'])}"
    if _number(r.get("run_s")):
        progress += f" · 已运行 {r['run_s'] / 3600:.3g}h"
    same = []
    for row in reversed(rows[-50:]):
        if same and not _same_setup(row, r):
            break
        same.append(row)
    progress += f" · 阶段 {_phase(r)} · 课程 {_course(r)} · 玩具 {_fmt(r.get('toys'))} · 种子 {_fmt(r.get('seed'))}"
    config = []
    for key, label in (
        ("wheel_wm_version", "轮WM版本"),
        ("gait_reward_version", "步态奖励版本"),
        ("actor_lr", "学习率"),
        ("gait_cost_scale", "步态系数"),
        ("contact_cost_scale", "接触系数"),
        ("risk_mix", "风险混合"),
        ("num_envs", "环境"),
        ("rollout", "采样长度"),
        ("wm_batch", "WM批量"),
        ("imagination_batch", "想象批量"),
        ("imagination_microbatch", "微批"),
        ("bptt_steps", "BPTT"),
    ):
        value = _fmt(r.get(key))
        if value != "—":
            config.append(label + " " + value)
    if "actor_graph" in r:
        config.append("CUDA Graph " + _graph(rows, []))
    d = details or _details(card, rows)
    lines = [
        title,
        progress,
        identity,
        *pace.lines(r),
        _current(r),
        "，".join(config),
        d["settings"],
        *_course_lines(rows),
        d["gate"],
        d["remaining"],
        d["trail"],
        d["episodes"],
        *d["signals"],
        *_trends(same),
        _feet(r),
    ]
    return "\n".join(line for line in lines if line)


def export_snapshot(card, rows, details=None):
    """Freeze both formats from the same observations, including a historical cutoff."""
    row = rows[-1] if rows else {}
    if details is None:
        details = distill.details(card, rows) if distill.matches(row) else _details(card, rows)
    text = feedback_text(card, rows, details)
    result = dict(feedback=text, result_row=_result_row(card, row, details))
    if details.get("review"):
        labels = distill.lines(row, details)
        result["short_feedback"] = "\n".join(filter(None, [
            *text.splitlines()[:2], labels[0], details.get("gate"),
            *distill.risk_review.lines(details["review"]),
        ]))
    return result


def _result_row(card, row, details):
    """A bounded export projection of the same evidence as the text report."""
    student = "student" in details
    strict = details.get("strict")
    if student:
        scope = "同档确定性学生" if row.get("student_phase") == "joint" else "同档自主学生"
        scores = details["student"]
    elif strict:
        scope = "严格窗"
        scores = dict(episodes=row.get("strict_episodes"), goal_rate=row.get("strict_success_rate"))
    elif "block_episodes" in row:
        scope = "碰后继续窗"
        scores = dict(episodes=row.get("block_episodes"), goal_rate=row.get("block_goal_rate"),
                      clean_goal_rate=row.get("block_clean_goal_rate"),
                      gentle_goal_rate=row.get("block_gentle_goal_rate"),
                      events_per_episode=row.get("block_mean_toy_events"), mean_peak_n=row.get("block_mean_peak_force_n"))
    elif "episodes_completed" in row:
        scope = "末轮完整回合"
        scores = dict(episodes=row.get("episodes_completed"), goal_rate=row.get("episode_goal_rate"),
                      clean_goal_rate=row.get("episode_clean_goal_rate"))
    else:
        scope, scores = "", {}
    n = scores.get("episodes")
    if not _number(n) or n <= 0:
        scores = {}
    observed = (card.get("allocation") or {}).get("observed") or ()
    kl_stop = row.get("ppo_kl_stop")
    ppo_n = row.get("mix_i_ppo_episodes")
    explored = _number(ppo_n) and ppo_n > 0

    def percent(value):
        return round(value * 100, 6) if _number(value) and 0 <= value <= 1 else None

    # Fixed keys only. Never forward raw metric names, paths, error text or process metadata.
    return {
        "任务": _label(card.get("name")), "主机": _label(card.get("host")),
        "实测 GPU": ",".join(str(i) for i in observed if type(i) is int and i >= 0),
        "状态": _STATES.get(card.get("state")), "日志轮次": row.get("iteration"), "保存轮次": card.get("saved"),
        "实验/课程": distill._course(row) if student else _course(row),
        **_experiment(card, row),
        "K 初始化": distill.k_origin(row), "混采阶段": row.get("mixed_phase"),
        "训练阶段": distill._phase(row) if student else _phase(row),
        "末轮实际学习率": _scalar(row, "learning_rate" if student else "actor_lr"),
        "教师轮次": row.get("teacher_iteration"), "教师玩具数": row.get("teacher_toys"),
        "环境数": row.get("num_envs"), "采样长度": row.get("rollout"),
        "速度档位(m/s)": row.get("teacher_speed"), "步频(Hz)": row.get("gait_hz"),
        "末轮教师目标(%)": percent(row.get("teacher_probability")),
        "末轮确定性目标(%)": percent(row.get("mix_i_greedy_target")),
        "末轮 PPO 探索目标(%)": percent(row.get("mix_i_ppo_target")),
        "玩具数": row.get("toys"), "末轮种子": row.get("seed"),
        "回合口径": scope, "同档轮数": details.get("student", {}).get("iterations"), "回合数": n,
        "到达率(%)": percent(scores.get("goal_rate")), "轻碰达标率(%)": percent(scores.get("gentle_goal_rate")),
        "无碰撞到达率(%)": percent(scores.get("clean_goal_rate")),
        "事件/局": scores.get("events_per_episode"), "平均峰力(N)": scores.get("mean_peak_n"),
        "跌倒数": scores.get("falls"), "出界数": scores.get("outside"), "超时数": scores.get("timeouts"),
        "末轮学生 X 前速(m/s)": row.get("student_forward_mps"),
        "末轮教师实控(%)": percent(row.get("teacher_fraction")), "末轮模仿权重系数": row.get("imitation_scale"),
        "末轮全物理(%)": percent(row.get("dr_physics_full_share")),
        "末轮强视觉(%)": percent(row.get("dr_vision_heavy_share")),
        "末轮 PPO 实控(%)": percent(row.get("mix_i_ppo_fraction")), "末轮 PPO 探索回合": ppo_n,
        "末轮 PPO 探索到达率(%)": percent(row.get("mix_i_ppo_goal_rate")) if explored else None,
        "末轮 PPO 探索轻碰达标率(%)": percent(row.get("mix_i_ppo_gentle_goal_rate")) if explored else None,
        "末轮 PPO 奖励": row.get("ppo_reward"), "末轮 PPO 近似 KL": row.get("ppo_approx_kl"),
        "末轮 PPO 触发 KL 早停": int(kl_stop) if kl_stop in (0, 1) else None,
        "末轮关节 MAE(rad)": row.get("joint_mae_rad"), "末轮触地记录对计划误差(cm)": row.get("landing_observed_error_cm"),
        "末轮风险图损失": row.get("risk_field_loss"), "末轮风险图 Brier": row.get("risk_field_brier"),
        "末轮后轮总成风险图损失": row.get("wheel_field_loss"),
        "末轮后轮总成风险图 Brier": row.get("wheel_field_brier"),
        "末轮 PPO 样本数": row.get("ppo_samples"),
        "末轮 PPO 全身重碰代价": row.get("mix_i_cost_impact_hard"),
        "末轮 PPO 超力代价": row.get("mix_i_cost_impact_excess"),
        "末轮 PPO 后部接触代价": row.get("mix_i_cost_rear_contact"),
        "末轮 PPO 触地偏差代价": row.get("mix_i_cost_touchdown"),
        **{f"首程{label}重碰回合数": row.get(key + "_hard_episodes")
           for key, label in (("wheel_assembly", "后轮总成"), ("wheel", "轮胎"), ("rear", "后腿"))},
        **{f"首程{label}重碰率(%)": percent(row.get(key + "_hard_rate"))
           for key, label in (("wheel_assembly", "后轮总成"), ("wheel", "轮胎"), ("rear", "后腿"))},
        "末轮120ms重碰实测(%)": percent(row.get("future_hard_rate")),
        "末轮120ms重碰预测(%)": percent(row.get("future_hard_pred")),
        "末轮120ms重碰 Brier": row.get("future_hard_brier"),
        "末轮120ms重碰 BSS": row.get("future_hard_bss"),
        "末轮120ms左后重碰实测(%)": percent(row.get("future_hard_rate_RL")),
        "末轮120ms右后重碰实测(%)": percent(row.get("future_hard_rate_RR")),
        "末轮120ms窗提前80ms召回率(%)": percent(row.get("warn80_120_recall")),
        "末轮120ms窗提前80ms误报率(%)": percent(row.get("warn80_120_fpr")),
        "分窗重碰预警权重": row.get("lead80_weight"),
        "末轮确定性[80,120)ms阈值(%)": percent(row.get("lead80_threshold")),
        "末轮确定性[80,120)ms腿窗": row.get("lead80_samples"),
        "末轮确定性[80,120)ms重碰正例": row.get("lead80_positives"),
        "末轮确定性[80,120)ms命中": row.get("lead80_tp"),
        "末轮确定性[80,120)ms误报": row.get("lead80_fp"),
        "末轮确定性[80,120)ms召回率(%)": percent(row.get("lead80_recall")),
        "末轮确定性[80,120)ms精确率(%)": percent(row.get("lead80_precision")),
        "末轮确定性[80,120)ms误报率(%)": percent(row.get("lead80_fpr")),
        "末轮确定性[80,120)ms分箱近似AP(%)": percent(row.get("lead80_ap")),
        "末轮确定性[80,120)ms Brier": row.get("lead80_brier"),
        "末轮确定性[80,120)ms BSS": row.get("lead80_bss"),
        "末轮分窗重碰训练损失": row.get("lead80_loss"),
        **{f"末轮确定性[80,120)ms{leg}{label}(%)": percent(row.get(f"lead80_{leg.lower()}_{k}"))
           for leg in distill._LEGS for k, label in distill._LEAD_RATES},
        "末轮奖励": _scalar(row, "reward"), "末轮 WM 损失": row.get("wm_loss"),
        "末轮净速(m/s)": row.get("net_forward_mps"), "末轮 X 前速(m/s)": row.get("forward_mps"),
        "末轮有效落点数": row.get("field_landings"), "末轮落点误差(cm)": _scalar(row, "field_target_error_cm"),
        "末轮精准落足率(%)": percent(_scalar(row, "field_precise_rate")),
        "末轮落点踩玩具率(%)": percent(_scalar(row, "field_toy_rate")),
        "末轮 FPM 误差(m)": _scalar(row, "fpm_xy_error_m"), "末轮轮力误差(N)": row.get("wheel_force_error_n"),
        "末轮碰撞代价": row.get("toy_collision_cost"), "末轮接触风险代价": row.get("contact_risk_cost"),
        "末轮梯度范数": row.get("grad_norm" if student else "policy_grad"),
        "末轮步/s": row.get("steps_per_s") if student else _scalar(row, "steps_per_s"),
        "末轮耗时(s)": _scalar(row, "elapsed_s"),
        **details.get("review", {}).get("csv", {}),
    }
