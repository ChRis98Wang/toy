"""Plain-text snapshots for comparing reward changes. Never export raw log text."""

import re
from statistics import median

from .insights import _course, _graph, _number, _phase, _sps

_STATES = {
    "live": "更新中",
    "finished": "完成",
    "stale": "更新停滞",
    "waiting": "等待数据",
    "error": "报错",
    "offline": "离线",
    "history": "指定轮次",
}
_DECISIONS = {"collect": "收集中", "hold": "维持", "promote": "升级", "demote": "降级", "warmup": "预热"}
_GATES = dict(
    goal_rate="到达率不足",
    gentle_rate="轻碰达标率不足",
    mean_events="事件数超限",
    mean_peak="峰值力超限",
    no_episodes="无完整回合",
    **{"pass": "通过"},
)
_SETUP = [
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
        "swing_forward_reward 摆动",
        "push_reward 蹬地",
    ),
    "代价": (
        "spread_cost 外张",
        "phase_cost 相位",
        "landing_cost 落点",
        "toy_collision_cost 碰撞",
        "contact_risk_cost 接触风险",
        "wheel_stumble_cost 绊轮",
        "approach_cost 接近",
    ),
    "运动": (
        "net_forward_mps 净速m/s",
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
    if not isinstance(value, str) or not re.fullmatch(r"[\w .·+()（）#—-]{1,80}", value):
        return "—"
    if re.search(
        r"(?i)token|password|secret|bearer|api[_-]?key|gh[pousr]_|github_pat_|\bsk-|[a-z0-9]{32}", value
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
            checks.append(f"已收集 {_fmt(r['block_elapsed_s'])}/{_fmt(r['block_min_seconds'])}秒")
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
        if eligible and not reference and _number(old.get(counter)) and old[counter] > 0:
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


def _scalar(row, key):
    x = _sps(row) if key == "steps_per_s" else row.get(key)
    if _number(x):
        return x
    return next((row[k] for k in _ALIASES.get(key, ()) if _number(row.get(k))), None)


def _current(row):
    parts = []
    for key, label in (
        ("reward", "奖励"),
        ("net_forward_mps", "净速m/s"),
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
                terms.append(label + ("代价" if group == "代价" else "奖励") + " " + _fmt(row[key]))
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
        result = f"{mid:.0f}" if key == "steps_per_s" and mid < 1e10 else _fmt(mid, rate)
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
    return [f"{heading}中位数（按已知配置分段，— 表示缺失）", *lines] if lines else ["缺少有效训练指标"]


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
            parts.append(label + " " + "/".join(_fmt(x, "loaded" in key) for x in values))
    return "本轮 FL/FR/RL/RR · " + "，".join(parts) if parts else ""


def feedback_text(card, rows) -> str:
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
    if not rows:
        return f"{title}\n{progress}\n暂无训练记录"
    if _number(r.get("policy_iteration")):
        progress += f" · 策略 #{_fmt(r['policy_iteration'])}"
    if _number(r.get("run_s")):
        progress += f" · 已运行 {r['run_s'] / 3600:.3g}h"
    same = []
    for row in reversed(rows[-50:]):
        if same and not _same_setup(row, r):
            break
        same.append(row)
    progress += (
        f" · 阶段 {_phase(r)} · 课程 {_course(r)} · 玩具 {_fmt(r.get('toys'))} · 种子 {_fmt(r.get('seed'))}"
    )
    config = []
    for key, label in (
        ("gait", "步态"),
        ("reward_profile", "奖励"),
        ("dr_profile", "DR"),
        ("waypoint_mode", "目标"),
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
        x = r.get(key)
        value = _label(x) if key in ("gait", "reward_profile", "dr_profile", "waypoint_mode") else _fmt(x)
        if value != "—":
            config.append(label + " " + value)
    if "actor_graph" in r:
        config.append("CUDA Graph " + _graph(rows, []))
    lines = [title, progress, _current(r), "，".join(config), *_course_lines(rows), *_trends(same), _feet(r)]
    return "\n".join(line for line in lines if line)
