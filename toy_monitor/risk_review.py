"""Read-only student evidence. The same frozen window feeds the UI, text and CSV."""
from collections import defaultdict
from statistics import fmean, median

CONFIG = tuple("""
rl_finetune source_iteration critic motion_k risk_grad_mode world_size front_square
anticipate_toys action_risk parallel_footholds risk_field_target landing_memory
impact_version diagnostic_scope anticipation_scope
adv_navigation_weight adv_fall_weight adv_toy_weight
""".split())
CHANNELS = {
    "time": "时间风险", "hard": "时间重碰", "field": "风险场", "history": "逐腿记忆",
    "history_hard": "记忆重碰", "map": "风险图", "map_history": "旧图", "map_sole": "足底图",
    "map_limb": "整腿图", "map_shuffle": "打乱地图", "wheel": "后轮总成", "writes": "本段风险写入",
}
CURVES = tuple("""
ppo_weighted_reward ppo_exact_kl_before ppo_exact_kl_after ppo_guard_kl_after ppo_kl_proposed ppo_backtracks
ppo_step_scale actor_lr_effective risk_lr_effective risk_head_grad_norm
action_risk_samples action_risk_guided_samples action_risk_rate action_risk_pred
action_risk_brier action_risk_base_gain action_risk_mirror_gain multi_base_gain multi_mirror_gain
sole_field_actual sole_field_pred sole_field_brier fork_sole_concordance fork_leg_concordance
global_steps_per_second max_sync_fraction ppo_value_navigation_loss ppo_value_fall_loss ppo_value_toy_loss ppo_value_total_loss
""".split()) + tuple(f"action_{key}_mae_rad" for key in CHANNELS)
COSTS = ("mix_i_cost_impact_hard", "mix_i_cost_impact_excess", "mix_i_cost_rear_contact")
CRITICS = {"standard": "标准单头", "privileged": "特权单头", "privileged-split": "特权三头"}
GROUP = ("task", "mixed_variant", "k_inputs", "profile", "dr_profile", "vision_dr", "action_profile",
         "risk_map_mode", "risk_field_mode", "teacher_iteration", "start_mode", "toy_shapes", *CONFIG)


def num(x):
    return type(x) in (float, int) and -1e80 < x < 1e80


def count(x):
    return num(x) and 0 <= x < 2**63 and int(x) == x


def ratio(n, d):
    return n / d if d else None


def show(v):
    return f"{v:.5g}" if num(v) else "—"


def pct(v):
    return f"{v:.2%}" if num(v) else "—"


def window(rows, size=100):
    """Last consecutive records, not the last N nonempty episodes."""
    end = rows[-1]
    chosen = []
    for r in reversed(rows[-size:]):
        if r.get("iteration") != end["iteration"] - len(chosen) or any(r.get(k) != end.get(k) for k in GROUP):
            break
        chosen.append(r)
    return chosen[::-1]


def weighted(rows, weight, keys, *, unit=False):
    """Use the same support for each of a group of measurements."""
    valid = [r for r in rows if count(r.get(weight)) and r[weight] > 0
             and all(num(r.get(k)) and (not unit or 0 <= r[k] <= 1) for k in keys)]
    n = sum(r[weight] for r in valid)
    return (int(n), *(ratio(sum(r[weight] * r[k] for r in valid), n) for k in keys))


def scorecard(rows, aggregate, csv):
    first, end = rows[0]["iteration"], rows[-1]["iteration"]
    result = aggregate(rows, "student_only")
    def stats(s, prefix):
        n = s.get("episodes", 0)
        if not n:
            return "无已结算回合"
        for k, label in (("episodes", "局"), ("goal_rate", "到达率"), ("gentle_goal_rate", "轻碰达标率"),
                         ("clean_goal_rate", "无碰到达率"), ("falls", "跌倒"), ("outside", "越界"),
                         ("timeouts", "超时"), ("faults", "故障"), ("events_per_episode", "碰撞/局"),
                         ("mean_peak_n", "峰力N")):
            if prefix:
                csv[prefix + label] = s.get(k)
        return (f"{int(n)} 局 · 到达 {pct(s.get('goal_rate'))} · 轻碰 {pct(s.get('gentle_goal_rate'))}"
                f" · 碰撞 {show(s.get('events_per_episode'))}/局 · 峰力 {show(s.get('mean_peak_n'))} N")
    csv.update({"窗口起轮": first, "窗口止轮": end, "窗口轮数": len(rows)})
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] if num(r.get(k)) else None for k in (
            "toys", "dr_physics_full_target", "dr_vision_heavy_target"))].append(r)
    lines = [f"#{first}–{end} · {len(rows)}/100 轮 · " + stats(result, "近100轮学生")]
    if result.get("episodes"):
        lines.append("无碰到达 " + pct(result.get("clean_goal_rate")) + " · " + " · ".join(
            name + " " + (str(int(result[k])) if count(result.get(k)) else "—")
            for k, name in (("falls", "跌倒"), ("outside", "越界"), ("timeouts", "超时"), ("faults", "故障"))))
    if len(groups) == 1:
        toys, full, heavy = next(iter(groups))
        lines.append(f"{show(toys)} 玩具 · 物理全强度 / 强视觉目标 {pct(full)} / {pct(heavy)}")
    if len(groups) > 1:
        lines.append("总计按局数加权。分档括号为物理全强度 / 强视觉目标，跨档不排名。")
        # Bound untrusted, continuously varying schedules in legacy logs.
        for (toys, full, heavy), part in sorted(groups.items(), key=lambda item: -(len(item[1])))[:12]:
            scope = f"{show(toys)} 玩具"
            if full is not None or heavy is not None:
                scope += f"（{pct(full)} / {pct(heavy)}）"
            lines.append(scope + f" · {len(part)} 轮 · " + stats(aggregate(part, "student_only"), None))
        if len(groups) > 12:
            lines.append(f"另有 {len(groups)-12} 个配置，仅计入合计。")
        csv["近100轮分档"] = " ｜ ".join(lines[3:] if result.get("episodes") else lines[2:])
    for group, name in (("teacher_only", "教师"), ("explore", "PPO 探索")):
        items = rows if group == "teacher_only" else [
            {group: {k[10:]: v for k, v in x.items() if k.startswith("mix_i_ppo_")}} for x in rows]
        scores = aggregate(items, group)
        if scores.get("episodes"):
            lines.append(name + "另计 · " + stats(scores, "近100轮"+name))
    if len(rows) == 100:
        for region, half in (("前50", rows[:50]), ("后50", rows[50:])):
            suffix = f"（{region}轮）"
            csv["近100轮"+region+"玩具数"] = ",".join(str(t) for t in sorted({x["toys"] for x in half if num(x.get("toys"))}))
            if len(groups) == 1:
                lines.append(suffix + " " + stats(aggregate(half, "student_only"), region+"轮学生"))
    for key, name in (("elapsed_s", "耗时 s/轮"), ("teacher_fraction", "教师实控"), ("mix_i_ppo_fraction", "探索实控")):
        values = [r[key] for r in rows if num(r.get(key))]
        if values:
            csv["近100轮均值 " + name] = fmean(values)
    timing = [name + " " + fn(csv["近100轮均值 " + name]) for name, fn in (
        ("耗时 s/轮", show), ("教师实控", pct), ("探索实控", pct)) if "近100轮均值 " + name in csv]
    if timing:
        lines.append("轮均 · " + " · ".join(timing))
    return lines


def learning(rows, csv):
    r = rows[-1]
    lines = []
    if r.get("rl_finetune"):
        critic = CRITICS.get(str(r.get("critic")), "未记录")
        csv.update({"Critic": critic, "源学生轮次": r.get("source_iteration"),
                    "提前预警辅助": r.get("anticipate_toys"), "卡数": r.get("world_size")})
        extra = ("开启" if r["anticipate_toys"] else "关闭") if r.get("anticipate_toys") in (0, 1) else "未记录"
        lines.append(f"无教师 · Critic {critic} · 分窗辅助监督{extra}")
        if r.get("critic") in ("privileged", "privileged-split"):
            weights = [r.get(f"adv_{k}_weight") for k in ("navigation", "fall", "toy")]
            if all(num(v) for v in weights):
                label = "优势" if r.get("critic") == "privileged-split" else "回报"
                lines.append(label + "合成权重 · 导航 / 跌倒 / 玩具 " + " / ".join(map(show, weights)))
                csv.update({k+"优势权重": v for k, v in zip(("导航", "跌倒", "玩具"), weights)})
            else:
                lines.append("合成权重未写入日志，请核对训练版本。")
    if r.get("front_square") in (0, 1):
        csv["起点前方方阵"] = int(r["front_square"])
        lines.append("布局 · " + ("起点前方方阵" if r["front_square"] else "旧版布局"))
    if num(r.get("gait_stage")):
        lines.append(f"步态课程 {int(r['gait_stage'])} · 引导权重 {show(r.get('gait_weight'))}")
    if num(r.get("world_size")) and r["world_size"] > 1:
        lines.append(f"{int(r['world_size'])} 卡 · 全局 {show(r.get('global_envs'))} 环境 · "
                     f"{show(r.get('global_steps_per_second'))} 步/s · 最大同步占比 {pct(r.get('max_sync_fraction'))}")
        if r.get("diagnostic_scope") == "local":
            lines.append("结算回合全局汇总。奖励与常规诊断为记录卡本地值，KL 取各卡最大值。")
    n, reward = weighted(rows, "ppo_samples", ("ppo_reward",))
    if n:
        csv.update({"近100轮PPO样本": n, "近100轮每探索步净奖励": reward})
        lines.append(f"{n} 探索步 · 每步净奖励 {show(reward)}")
        m, objective = weighted(rows, "ppo_samples", ("ppo_weighted_reward",))
        if m:
            csv.update({"近100轮加权奖励样本": m, "近100轮每探索步加权奖励": objective})
            lines.append(f"每步加权奖励 {show(objective)} · {m} 步，仅在相同权重下对比")
        m, hard, excess, rear = weighted(rows, "ppo_samples", COSTS)
        if m:
            costs = hard + excess + rear
            lines.append(f"重碰 {show(hard)} + 超力 {show(excess)} + 后轮 {show(rear)} = {show(costs)}"
                         f"（{m} 步，已扣，另有事件等代价）")
            csv.update({"近100轮附加代价样本": m, "近100轮重碰代价": hard, "近100轮超力代价": excess,
                        "近100轮后轮代价": rear, "近100轮三项代价": costs})
        elif r.get("rl_finetune"):
            lines.append("三项代价未完整记录，无法从净奖励反推。")
    elif r.get("ppo_samples") == 0:
        lines.append("窗口内无有效 PPO 奖励样本。")
    value_lines = []
    for k, label in (("total", "合计回报"), ("navigation", "导航"), ("fall", "跌倒"), ("toy", "玩具")):
        m, loss = weighted(rows, "ppo_samples", (f"ppo_value_{k}_loss",))
        if m:
            csv["近100轮"+label+"价值损失"] = loss
            value_lines.append(label+" "+show(loss))
    if value_lines:
        lines.append("按探索步加权的价值损失 · " + " / ".join(value_lines))
    values = [x["ppo_exact_kl_after"] for x in rows if num(x.get("ppo_exact_kl_after")) and x.get("ppo_samples") != 0]
    if values:
        csv.update({"近100轮精确KL轮数": len(values), "近100轮精确KL中位": median(values),
                    "近100轮精确KL最大": max(values), "末轮精确KL": r.get("ppo_exact_kl_after")})
        lines.append(f"更新后精确 KL · 中位 {show(median(values))} · 最大 {show(max(values))} · 有效 {len(values)} 轮")
    steps = [x for x in rows if count(x.get("ppo_samples")) and x["ppo_samples"] > 0 and x.get("ppo_kl_stop") in (0, 1)]
    if steps:
        stopped = sum(bool(x["ppo_kl_stop"]) for x in steps)
        lines.append(f"KL 早停 {stopped}/{len(steps)} 轮")
        csv.update({"近100轮早停次数": stopped, "近100轮早停统计轮数": len(steps)})
    for label, keys in (
        ("末轮", (("ppo_kl_proposed", "提议 KL"), ("ppo_exact_kl_after", "精确 KL"), ("ppo_backtracks", "回退次数"),
                 ("actor_lr_effective", "Actor LR"), ("risk_lr_effective", "风险 LR"))),
        ("末轮价值损失", (("ppo_value_navigation_loss", "导航"), ("ppo_value_fall_loss", "跌倒"),
                        ("ppo_value_toy_loss", "玩具"))),
    ):
        parts = [name + " " + show(r[k]) for k, name in keys if num(r.get(k))]
        if parts:
            lines.append(label + " · " + " · ".join(parts))
            csv.update({label + name: r[k] for k, name in keys if num(r.get(k))})
    return lines


def confusion(rows, prefix, alert=None):
    totals = [0] * 4
    keys = [prefix + "samples", prefix + "positives", (alert or prefix) + "tp", (alert or prefix) + "fp"]
    for r in rows:
        n, pos, tp, fp = values = [r.get(k) for k in keys]
        if all(count(v) for v in values) and tp <= pos and fp <= n - pos:
            totals = [a + int(b) for a, b in zip(totals, values)]
    n, pos, tp, fp = totals
    if not n:
        return None
    return dict(腿窗=n, 正例=pos, 命中=tp, 误报=fp, 漏报=pos-tp, 召回率=ratio(tp, pos),
                精确率=ratio(tp, tp+fp), 误报率=ratio(fp, n-pos))


def prediction(rows, csv):
    lines = []
    n, y, p, b = weighted(rows, "future_risk_samples", ("future_hard_rate", "future_hard_pred", "future_hard_brier"), unit=True)
    if n:
        skill = 1 - b / (y * (1-y)) if 0 < y < 1 else None
        lines.append(f"120 ms 全学生重碰 · {n} 腿窗 · 实测 {pct(y)} / 预测 {pct(p)} · Brier {show(b)} · BSS {show(skill)}")
        csv.update({"近100轮120ms腿窗": n, "近100轮重碰实测率": y, "近100轮重碰预测率": p,
                    "近100轮重碰Brier": b, "近100轮重碰BSS": skill})
    for ms in (120, 200):
        valid = []
        for x in rows:
            vals = [x.get(f"warn80_{ms}_{k}") for k in ("onsets", "detected", "quiet", "false")]
            if all(count(v) for v in vals) and vals[1] <= vals[0] and vals[3] <= vals[2]:
                valid.append(vals)
        if valid:
            pos, tp, neg, fp = [int(sum(c)) for c in zip(*valid)]
            prefix = f"近100轮单点80ms用{ms}ms"
            csv.update({prefix+k: v for k, v in (("突发", pos), ("命中", tp), ("无重碰", neg), ("误报", fp),
                                                   ("召回率", ratio(tp, pos)), ("误报率", ratio(fp, neg)))})
            lines.append(f"+80 ms 单点 · {ms} ms 累积预测 · 召回 {pct(ratio(tp, pos))}（{tp}/{pos}）"
                         f" · 误报 {pct(ratio(fp, neg))}（{fp}/{neg}）")
    threshold = next((x["lead80_threshold"] for x in reversed(rows) if num(x.get("lead80_threshold"))), None)
    if num(threshold) and 0 <= threshold <= 1:
        same = [x for x in rows if x.get("lead80_threshold") == threshold]
        for label, base, key in ((pct(threshold), "lead80_", "lead80_"), ("1%", "lead80_", "lead80_p01_"),
                                 ("2%", "lead80_", "lead80_p02_"), ("跨环境校准", "lead80_cross01_", "lead80_cross01_")):
            data = confusion(same, base, key)
            if not data:
                continue
            main = key == "lead80_"
            if main:
                csv["近100轮预警阈值"] = threshold
                lines.append(f"确定性学生 [80,120) ms 首次重碰 · {data['腿窗']} 腿窗 · 正例 {data['正例']} · 漏报 {data['漏报']}")
            prefix = "近100轮预警" + ("主阈值" if main else label)
            csv.update({prefix+k: v for k, v in data.items()})
            lines.append(f"{label} · 召回 {pct(data['召回率'])} · 精确 {pct(data['精确率'])} · 误报 {pct(data['误报率'])}")
        calibrated = [x for x in same if count(x.get("lead80_samples")) and count(x.get("lead80_positives"))
                      and x["lead80_positives"] <= x["lead80_samples"]]
        count_pred, predicted = weighted(calibrated, "lead80_samples", ("lead80_mean_pred",), unit=True)
        if count_pred:
            actual = sum(x["lead80_positives"] for x in same if count(x.get("lead80_samples"))
                         and count(x.get("lead80_positives")) and num(x.get("lead80_mean_pred"))
                         and 0 <= x["lead80_mean_pred"] <= 1 and x["lead80_positives"] <= x["lead80_samples"])
            csv.update({"近100轮预警校准腿窗": count_pred, "近100轮预警正例率": actual/count_pred, "近100轮预警均值": predicted})
            lines.append(f"预警校准 · 实测 {pct(actual/count_pred)} / 预测 {pct(predicted)} · {count_pred} 腿窗")
        aps = [x["lead80_ap"] for x in same if num(x.get("lead80_ap")) and 0 <= x["lead80_ap"] <= 1]
        if aps:
            csv["近100轮分窗AP中位"] = median(aps)
            lines.append(f"逐轮分箱 AP 中位 {pct(median(aps))} · 有效 {len(aps)} 轮")
    for period in ("80_120", "120_200"):
        for group, suffix in (("", "全腿"), ("rear_", "后腿")):
            for kind, event in (("contact", "接触"), ("hard", "重碰")):
                stem = f"toy_{period}_{group}{kind}_"
                x = confusion(rows, stem+"cross01_")
                total, error = weighted(rows, stem+"samples", (stem+"brier",), unit=True)
                if not total:
                    continue
                name = f"[{period.replace('_', ',')}) ms {suffix}{event}"
                csv.update({"近100轮"+name+"Brier": error, "近100轮"+name+"腿窗": total})
                line = f"{name} · Brier {show(error)} · {total} 腿窗"
                if x:
                    csv.update({"近100轮"+name+"跨环境"+k: v for k, v in x.items()})
                    line += f" · 跨环境召回 {pct(x['召回率'])} / 误报 {pct(x['误报率'])}"
                lines.append(line)
    return lines


def map_quality(rows, csv):
    lines = []
    for base, title in (("sole_field_", "实落足底"), ("fork_sole_", "分叉足底"), ("fork_leg_", "分叉整腿")):
        n, y, p, b = weighted(rows, base+"count", tuple(base+k for k in ("actual", "pred", "brier")), unit=True)
        if n:
            skill = 1 - b / (y*(1-y)) if 0 < y < 1 else None
            lines.append(f"{title} · {n} 标签 · 碰玩具实测 {pct(y)} / 预测 {pct(p)} · Brier {show(b)} · BSS {show(skill)}")
            csv.update({"近100轮"+title+k: value for k, value in (("样本", n), ("实测率", y), ("预测率", p), ("Brier", b), ("BSS", skill))})
        m, correct = weighted(rows, base+"pairs", (base+"concordance",), unit=True)
        if m:
            lines.append(f"{title} · {m} 对 · 风险排序一致率 {pct(correct)}")
            csv.update({"近100轮"+title+"对数": m, "近100轮"+title+"排序一致率": correct})
    if not lines:
        lines.append("未记录可核验的物理标签。几何风险场得分不能代替真实踩玩具准确性。")
    for title, fields in (
        ("物理分叉", (("sampled", "采样"), ("groups", "保留"), ("aa_mismatch", "同动作不符"),
                    ("live_mismatch", "主轨迹不符"), ("multi_cell_groups", "多落点"))),
        ("同状态结果", (("mixed_sole_groups", "足底分歧组"), ("mixed_leg_groups", "整腿分歧组"),
                      ("leg_only", "仅腿碰玩具"), ("no_landing", "未触地"))),
        ("同点不同弧线", (("path_pairs", "配对"), ("path_better", "抬高后避开"), ("path_worse", "抬高后新增"))),
    ):
        parts = []
        for key, label in fields:
            values = [int(x["fork_"+key]) for x in rows if count(x.get("fork_"+key))]
            if values:
                parts.append(f"{label} {sum(values)}")
                csv["近100轮"+title+label] = sum(values)
        if parts:
            lines.append(title + " · " + " / ".join(parts))
    pairs = [(x.get("fork_path_pairs"), x.get("fork_path_better"), x.get("fork_path_worse")) for x in rows]
    valid = [(n, a+b) for n, a, b in pairs if all(map(count, (n,a,b))) and 0 < n and a+b <= n]
    if valid:
        n, flips = map(sum, zip(*valid))
        csv["近100轮同点弧线结果改变率"] = flips/n
        lines.append(f"同落点换弧线改变整腿碰撞结果 {pct(flips/n)}（{int(flips)}/{int(n)}）"
                     + (" · V2 同点共用一个预测，无法区分两条弧线。" if
                        rows[-1].get("parallel_footholds") == "path_toy_sole_leg_v2" else ""))
    return lines


def conditional(rows, csv):
    r = rows[-1]
    multi = r.get("action_risk") == "action_risk_multistep_sole_v1"
    lines = []
    if not r.get("action_risk") and not any("action_risk_samples" in x for x in rows):
        return lines
    if r.get("action_risk"):
        lines.append("多步动作 · 任一足底接触玩具" if multi else "单步动作 · 任一腿重碰玩具")
    n, rate, pred, score = weighted(rows, "action_risk_samples",
                                    ("action_risk_rate", "action_risk_pred", "action_risk_brier"), unit=True)
    if n:
        csv.update({"近100轮动作风险样本": n, "近100轮动作风险实测率": rate, "近100轮动作风险预测率": pred, "近100轮动作风险Brier": score})
        lines.append(f"{n} 条 · 实测 {pct(rate)} / 预测 {pct(pred)} · Brier {show(score)}")
    base, weight = ("multi_", "multi_contrast_samples") if multi else ("action_risk_", "action_risk_samples")
    m, blind, mirror = weighted(rows, weight, (base+"base_gain", base+"mirror_gain"))
    if m:
        lines.append(f"相对零偏移 / 镜像的 Brier 改善 {show(blind)} / {show(mirror)} · {m} 条，同一标签复算")
        csv.update({"近100轮动作对照样本": m, "近100轮零偏移Brier改善": blind, "近100轮镜像Brier改善": mirror})
    for key, title in (("multi_pretrain_samples", "预热"), ("action_risk_samples", "拟合"), ("action_risk_guided_samples", "直接引导")):
        counts = [int(x[key]) for x in rows if count(x.get(key))]
        if counts:
            csv["近100轮"+title+"样本"] = sum(counts)
            lines.append(f"{title} {sum(counts)} 条 · {len(counts)} 轮有记录")
    if multi:
        for event, label in (("multi_sole_hard_", "足底重碰"), ("multi_200ms_rl_", "左后足接触"),
                             ("multi_200ms_rr_", "右后足接触")):
            m, y, p, b = weighted(rows, "action_risk_samples", tuple(event+k for k in ("rate", "pred", "brier")), unit=True)
            if m:
                lines.append(f"200 ms {label} · 实测 {pct(y)} / 预测 {pct(p)} · Brier {show(b)} · {m} 条")
                csv.update({"近100轮多步"+label+k: v for k, v in (("实测率", y), ("预测率", p), ("Brier", b))})
    if "近100轮直接引导样本" not in csv:
        lines.append("直接引导样本未记录。")
    return lines


def sensitivity(rows, csv):
    # Sparse audits may be a few layouts old. Do not impute a zero if absent.
    lines = []
    for r in reversed(window(rows, 500)):
        if not count(r.get("action_probe_steps")) or not r["action_probe_steps"]:
            continue
        prefix = f"动作回放 #{r['iteration']} · {show(r.get('toys'))} 玩具 · 种子 {show(r.get('seed'))}"
        lines.append(prefix + f" · {int(r['action_probe_steps'])} 步 · 重放最大误差 {show(r.get('action_probe_replay_max_rad'))} rad")
        csv.update({"动作回放"+k: r.get(key) for k, key in (("轮次", "iteration"), ("玩具", "toys"), ("种子", "seed"),
                    ("步数", "action_probe_steps"), ("最大误差rad", "action_probe_replay_max_rad"),
                    ("重碰前腿窗", "action_probe_prehard_legs"), ("对照腿窗", "action_probe_negative_legs"))})
        if r["iteration"] < rows[-1]["iteration"] - 99:
            lines.append("本次回放早于当前 100 轮窗口，单独列出。")
        changes = []
        for key, name in CHANNELS.items():
            a = r.get("action_"+key+"_mae_rad")
            if not num(a) or a < 0:
                continue
            values = [a]
            for part in ("prehard", "negative"):
                n = r.get(f"action_probe_{part}_legs")
                v = r.get(f"action_{key}_{part}_rad")
                values.append(v if count(n) and n > 0 and num(v) and v >= 0 else None)
            csv.update({name+label+"变化rad": v for label, v in zip(("动作", "重碰前", "对照"), values)})
            changes.append(name + " · " + " / ".join(map(show, values)))
        if changes:
            lines.append(f"同状态屏蔽后关节 MAE（rad） · 全部 / 重碰前 / 对照"
                         f" · 后两项腿窗 {show(r.get('action_probe_prehard_legs'))} / {show(r.get('action_probe_negative_legs'))}")
            lines.extend(changes)
        for name, label in (("map", "几何图"), ("wheel", "后轮几何图")):
            cells = r.get("probe_"+name+"_cells")
            skill = r.get("probe_"+name+"_skill")
            if count(cells) and cells and num(skill):
                lines.append(f"{label} · {int(cells)} 格 · 相对常数的 MSE 改善 {pct(skill)}")
                csv[label+"技能分"] = skill
        break
    if not lines:
        lines.append("未找到有效动作回放。动作修正为零不能判定 Actor 忽略了风险。")
    for r in reversed(window(rows, 100)):
        if num(r.get("risk_control_norm_ratio")):
            lines.append(f"#{r['iteration']} 共享特征梯度 · 风险/控制范数比 {show(r['risk_control_norm_ratio'])}"
                         f" · 余弦 {show(r.get('risk_control_cosine'))}")
            csv.update({"梯度审计轮次": r["iteration"], "风险控制梯度范数比": r["risk_control_norm_ratio"],
                        "风险控制梯度余弦": r.get("risk_control_cosine")})
            break
    for r in reversed(window(rows, 100)):
        changes = [(label, r.get("rl_delta_"+key+"_l2")) for key, label in (
            ("actor", "Actor"), ("transformer", "Transformer"), ("future_risk", "未来风险"),
            ("risk_field", "风险图"), ("action_risk", "动作风险")) if num(r.get("rl_delta_"+key+"_l2"))]
        if changes:
            lines.append(f"#{r['iteration']} 参数变化 L2 · " + " · ".join(f"{k} {show(v)}" for k, v in changes))
            csv["模块更新审计轮次"] = r["iteration"]
            csv.update({k+"参数变化L2": v for k, v in changes})
            break
    return lines


def build(card, rows, aggregate):
    if not rows or not count(rows[-1].get("iteration")):
        return {}
    r = rows[-1]
    tail = window(rows)
    csv, panels = {}, []
    def add(title, body):
        if body:
            panels.append(dict(title=title, lines=body))
    add("近 100 轮 · 确定性学生" if r.get("student_phase") == "joint" else "近 100 轮 · 自主学生",
        scorecard(tail, aggregate, csv))
    add("PPO 奖励与更新", learning(tail, csv))
    add("玩具碰撞预警", prediction(tail, csv))
    add("动作条件风险", conditional(tail, csv))
    if r.get("mixed_variant") == "K" or r.get("k_inputs"):
        add("落足图与整腿风险", map_quality(tail, csv))
        add("风险是否改变动作", sensitivity(rows, csv))
        add("闭环实测 · 屏蔽减正常", paired(card, r, csv))
    return dict(csv=csv, panels=panels, iterations=len(tail))


def lines(review):
    for panel in (review or {}).get("panels", ()):
        yield panel["title"] + " · " + " ｜ ".join(panel["lines"])


def paired(card, row, csv):
    labels = {"memory": "风险记忆", "time": "时间风险", "space": "空间输入（含几何证据）",
              "wheel": "后轮图", "latest": "历史图", "neutral": "置中", "shuffle": "乱序",
              "sole": "足底图", "limb": "整腿图"}
    lines = []
    for x in card.get("_risk_pairs", ()):
        if x["iteration"] > row["iteration"] or x["mode"] != row.get("k_inputs"):
            continue
        heading = f"{x['toys']} 玩具 · {labels[x['mask']]}"
        title = f"闭环{x['toys']}-{x['mask']}"
        csv.update({title + k: x[key] for key, k in (("iteration", "轮次"), ("seed", "起始种子"),
                                                    ("layouts", "布局"), ("episodes", "每组局数"))})
        lines.append(f"#{x['iteration']} · {heading} · {x['layouts']} 图 · 每组 {x['episodes']} 局")
        notes = []
        for k, name, unit in (("per_m", "碰撞/净前进米", ""), ("events", "碰撞/局", ""),
                              ("peak", "峰力", " N"), ("wheel_hard_episodes", "后轮重碰", "pp"),
                              ("rear_hard_episodes", "后腿重碰", "pp"),
                              ("wheel_assembly_hard_episodes", "总成重碰", "pp"),
                              ("goals", "到达", "pp"), ("gentle_goals", "轻碰", "pp"),
                              ("falls", "跌倒", "pp"), ("speed", "净前速", " m/s")):
            a, b = x["on"].get(k), x["off"].get(k)
            if num(a) and num(b):
                delta = (b-a)*(100 if unit == "pp" else 1)
                notes.append(f"{name} {delta:+.3g}{unit}")
                csv.update({title + name + suffix: value for suffix, value in
                            (("正常", a), ("屏蔽", b), ("差"+unit, delta))})
            elif k == "per_m":
                notes.append("净前进不足，不计每米碰撞")
        lines.append(" · ".join(notes))
    if lines:
        return ["全物理与强视觉 · 纯学生 · 碰撞差为正表示屏蔽后碰撞增加，pp 为百分点。", *lines]
    return ["无匹配的独立仿真对照，不能从预测分数或动作变化推断减碰收益。"]


def archive(directory, card, rows, aggregate):
    """Local, passive poller only. Freeze complete, disjoint [100n+1,100n+100] blocks."""
    from hashlib import sha256
    from html import escape
    import os
    from pathlib import Path
    import tempfile

    columns = ("轮次", "玩具", "布局种子", "自主局数", "到达率", "轻碰率", "碰撞/局", "平均峰力 N",
               "跌倒", "越界", "探索步", "净奖励/步", "更新后 KL", "拟合样本", "直接引导样本", "动作风险 Brier")
    for i in range(99, len(rows)):
        end = rows[i]["iteration"]
        if not count(end) or end == 0 or end % 100:
            continue
        span = window(rows[i-99:i+1])
        if len(span) != 100:
            continue
        review = build({}, span, aggregate)
        title = f"{card['host']} · {card['name']} · #{int(end)-99}–{int(end)}"
        buf = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
               '<meta name="viewport" content="width=device-width,initial-scale=1">',
               f'<title>{escape(title)}</title>',
               '<style>body{font:15px/1.7 system-ui;color:#14283f;padding:2vw;margin:auto;max-width:1450px}'
               'h1{font-size:1.6em}h2{font-size:1.15em;color:#13645a;border-top:1px solid #cedcd8;padding-top:1em}'
               'table{border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums;width:100%}'
               'section{overflow:auto;max-height:75vh}th{background:#153850;position:sticky;top:0;color:white}'
               'td,th{padding:6px;text-align:right}tr:nth-child(odd){background:#f1f6f9}</style>',
               f'<h1>{escape(title)}</h1><p>实验 {card["id"]} · 连续 100 轮归档 · 缺项显示 —</p>']
        for panel in review["panels"]:
            # A later independent simulation cannot be backdated into a past block.
            if not panel["title"].startswith("闭环"):
                buf.append("<h2>" + escape(panel["title"]) + "</h2>" + "<br>".join(map(escape, panel["lines"])))
        buf.append("<h2>逐轮明细</h2><section><table><thead><tr>" +
                   "".join(f"<th>{k}</th>" for k in columns) + "</tr></thead><tbody>")
        for row in span:
            s = aggregate([row], "student_only")
            cells = [str(int(row["iteration"])), show(row.get("toys")),
                     str(int(row["seed"])) if count(row.get("seed")) else "—", show(s.get("episodes")),
                     pct(s.get("goal_rate")), pct(s.get("gentle_goal_rate")),
                     *(show(s.get(k)) for k in ("events_per_episode", "mean_peak_n", "falls", "outside")),
                     *(show(row.get(k)) for k in ("ppo_samples", "ppo_reward", "ppo_exact_kl_after",
                                                 "action_risk_samples", "action_risk_guided_samples")),
                     show(row.get("action_risk_brier")) if (num(row.get("action_risk_samples"))
                                                            and row["action_risk_samples"] > 0) else "—"]
            buf.append("<tr>" + "".join(f"<td>{v}</td>" for v in cells) + "</tr>")
        buf.append("</tbody></table></section></html>")
        content = "\n".join(buf).encode()
        # Only opaque, locally computed identifiers enter paths. A rewritten log
        # receives its own file. Already published reports are never overwritten.
        target = Path(directory) / f'{card["id"]}-{int(end):08d}-{sha256(content).hexdigest()[:12]}.html'
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory) as f:
            f.write(content)
            f.flush()
            try:
                os.link(f.name, target)
            except FileExistsError:
                pass
