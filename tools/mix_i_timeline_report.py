"""Offline checkpoint reports for a Mix I map and training duration study."""
import csv
from html import escape
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

if __package__:
    from .map_six_design import treatment
else:
    from map_six_design import treatment


_LEVELS = (16, 24, 48, 80)
_DONE = "Duration study completed. No automatic handoff."
_ARMS = {
    "legacy": ("旧版地图 · 开评分", "保留逐步插值写回和扫掠评分，用来衡量仅延长训练的效果。"),
    "anchored": ("锚定地图 · 开评分", "按里程计整格移动历史证据，保留扫掠评分，检验减少反复插值能否降低后轮重碰。"),
    "anchored-no-rank": ("锚定地图 · 关评分", "锚定历史证据，仅去掉候选落点的地图扫掠代价，保留支持过滤和其他风险输入，检验扫掠评分的额外作用。"),
    "single-lock": ("单锁点 · 原监督", "旧地图和扫掠评分保持不变，每次摆腿锁定一个落点。与 GPU 5 比较，检验停用记忆和风险的独立关节修正是否改善控制。"),
    "single-lock-fade": ("单锁点 · 渐退", "与 GPU 3 共用单锁点动作路径和旧地图。检验逐步降低教师目标权重、改为跟踪学生自选安全点能否减碰。"),
    "anchored-fade": ("锚定地图 · 渐退", "与 GPU 6 共用锚定历史地图和条件动作头。检验学生能否落在自主选择的安全点，同时减少碰撞与冲击。"),
}
_METRICS = (
    ("每局碰撞", "events_per_episode", None, 3),
    ("每净前进米碰撞", "events_per_net_x_m", None, 3),
    ("平均峰力 · N", "mean_peak_n", None, 2),
    ("后轮重碰率", "wheel_hard_rate", "wheel_hard_episodes", 2),
    ("到达率", "goal_rate", "goals", 2),
    ("轻碰达标率", "gentle_goal_rate", "gentle_goals", 2),
    ("跌倒率", "fall_rate", "falls", 2),
    ("前速 · m/s", "first_forward_mps", None, 3),
)


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _map_config(report):
    arm = report.get("arm", "legacy")
    active = treatment(arm, int(report["through"]))
    return arm, active.map_mode.split("-")[0], active.field_rank


def _map_study(report):
    arm, mode, rank = _map_config(report)
    name, experiment = _ARMS[arm]
    gpu = f" · GPU {escape(str(report['gpu']))}" if report.get("gpu") is not None else ""
    step = int(report["through"])
    schedule = ("连续训练只在指定目标轮次评估。"
                if report.get("continuous") else "第 2,400 轮首次比较分叉后 600 轮的结果。")
    if report.get("suite") == "fade":
        if report["trial"] == "E":
            experiment = "保留 E 的摆腿计划头与原监督，使用锚定地图和扫掠评分。E 有独立训练起点，仅与自身历史比较。"
        elif arm == "legacy":
            experiment = "原版 I 保留逐步插值写回、扫掠评分和原监督，作为 GPU 3 与 GPU 6 同轮次的参照。"
        elif arm == "anchored":
            experiment += "与 GPU 5 比较地图更新方式，并作为 GPU 7 的原监督参照。"
        if step == 1800:
            current = "分叉前复测，仍为原版地图、原动作头与原监督。"
        else:
            scale = report["health"]["imitation_scale"]
            current = f"分叉后训练 {step - 1800:,} 轮，地图为 {mode}，扫掠评分开启。教师目标损失倍率为 {scale:.2%}，教师实控为 0%。"
        return (f"<p><strong>本路方案　{name}（{arm}）{gpu}</strong><br>第 {step:,} 轮　{current}</p>"
                f"<p>{experiment}{schedule}</p>")
    current = ("分叉前的共同起点，三路均为旧版地图、开启扫掠评分。此处不能判断新地图效果。"
               if step == 1800 else f"分叉后已训练 {step - 1800:,} 轮，地图为 {mode}，扫掠评分{'开启' if rank else '关闭'}。")
    return f"""<p><strong>本路方案　{name}（{arm}）{gpu}</strong><br>第 {step:,} 轮　{current}</p>
<p>六卡并行方案为 E、I 各三路，每路一张 GPU。各组内三路共享第 1,800 轮的同一份旧版快照，从第 1,801 轮起按方案分叉。
{schedule}{experiment}</p>"""


def _landing_study(report):
    """Keep mixed on-policy measurements separate from the deterministic validation tables."""
    data = report.get("health", {}).get("landing")
    if not data:
        return ""
    end = int(report["through"])
    heading = (f"<h2>自主落足训练诊断 · 第 {max(1801, end - 599):,}–{end:,} 轮</h2>"
               "<p>混合难度，合并确定性学生与 PPO 探索学生。独立评估见分档表。</p>")
    if not data["rows"]:
        return heading + "<p>该窗口没有落足诊断记录。</p>"

    def value(key, fmt):
        return format(data[key], fmt) if _number(data[key]) else "—"

    lifts = []
    for kind, name in (("safe", "轮廓安全"), ("unsafe", "轮廓受阻"), ("unseen", "未知")):
        count = data[f"student_landing_{kind}_count"]
        rate = value(f"student_landing_{kind}_rate", ".2%")
        lifts.append(f"{name} {count:,}（{rate}）")
    cells = "".join(f"<td>{value(f'landing_paired_{k}_cm', '.3f')}</td>" for k in ("as", "at", "st"))
    return heading + f"""<p>有效记录 {data['rows']:,} 轮，起摆 {data['student_landing_lift_count']:,} 次。
{'，'.join(lifts)}。比例按全部起摆计算，未知点单列。</p>
<p>A 为首次实际支撑，S 为起摆时学生锁定的安全点，T 为教师计划点。
全部有效自主落地 {data['student_landing_observed_count']:,} 次，A–S 平均偏差 {value('student_landing_error_cm', '.3f')} cm。
下表仅计同次支撑中两种参照均有效的样本，按实际样本数加权。无样本时显示 —。</p>
<table><thead><tr><th>配对落地</th><th>A–S · cm</th><th>A–T · cm</th><th>S–T · cm</th></tr></thead>
<tbody><tr><td>{data['landing_paired_count']:,}</td>{cells}</tr></tbody></table>"""


def _level(report, n):
    def summary(row):
        values = dict(row)
        total = row.get("episodes")
        for _, key, count, _ in _METRICS:
            if count and _number(row.get(count)) and _number(total) and total > 0:
                values[key] = row[count] / total
        return values

    a, b, d = (r.get(n, r.get(str(n), {})) for r in (report["base"], report["current"], report["delta"]))
    return summary(a), summary(b), d


def _status(report):
    step = int(report["through"])
    done = step == 50000 and report["decision"] == _DONE
    fixed = report.get("policy") == "fixed-budget"
    passed = report.get("screen_passed", done or (not fixed and report["may_continue"])) is True
    if done and passed:
        return True, "复训研究已结束", "通过稳定减碰复核，不自动晋级。建议用未见布局复测高密度场景。"
    if not passed:
        if fixed:
            action = "仅按固定预算继续采集仿真数据。" if step < 50000 and report["may_continue"] else "本阶段采集结束。"
            return False, "未通过筛选", action + "结果用于仿真诊断，不用于晋级。"
        return False, "停训复核", "本次未通过。保留快照，逐图核查退步或双降不足的原因。"
    if step < 6000:
        return True, "通过本次安全复核", "本次只检验安全性，尚不能确认稳定减碰。"
    return True, "通过安全与稳定减碰复核", "同时检查高密度场景的轻碰达标率。"


def _panel(report, n, layouts):
    a, b, delta = _level(report, n)
    wins = delta.get("paired_wins")
    reductions = []
    for key in ("events_per_episode", "mean_peak_n"):
        value = delta.get(key + "_reduction")
        reductions.append(f"{value:.1%}" if _number(value) and a.get(key) else "—")
    rows = []
    for name, key, count, digits in _METRICS:
        cells = []
        for row in (a, b):
            value = row.get(key)
            fmt = f".{digits}{'%' if count else 'f'}"
            cells.append(format(value, fmt) if _number(value) else "—")
        change = delta.get(key)
        cells.append(f"{change * (100 if count else 1):+.{digits}f}" if _number(change) else "—")
        rows.append(f"<tr><th>{name}</th><td>{'</td><td>'.join(cells)}</td></tr>")
    return f"""<section><h3>{n} 玩具 <small>同图双降 {wins if _number(wins) else '—'} / {layouts}</small></h3>
<table><thead><tr><th>指标</th><th>迁移前</th><th>当前</th><th>变化</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<small>碰撞降幅 {reductions[0]}　平均峰力降幅 {reductions[1]}</small></section>"""


def render(report: dict) -> str:
    """Display the runner's decision without independently authorizing training."""
    trial, step, layouts = escape(str(report["trial"])), int(report["through"]), int(report["layouts"])
    text = {k: escape(str(report[k])) for k in ("seed", "num_envs", "decision", "original_verdict", "source", "student")}
    model = "E 用摆腿计划头锁定目标，减少落点漂移" if trial == "E" else "I 让条件动作头根据选定落点生成关节指令"
    pairing = "检验地图效果还需同组、同轮次、同布局比较锚定开评分与旧版，再比较锚定开关评分。"
    supervision = "教师始终提供训练标签。"
    if report.get("suite") == "fade":
        pairing = "对照组与渐退组按同源快照、同一轮次和相同布局比较，E 独立记录。"
        if treatment(report["arm"], step).fade_distill:
            supervision = ("教师目标损失倍率按累计轮次线性分段下降，第 2,400 轮为 26%，第 3,000 轮为 10%，第 6,000 轮归零。"
                           "学生起摆时锁定可见且轮廓无阻的自选点，首次有效支撑按该点考核。不可见点不作安全标签。")
    passed, result, advice = _status(report)
    policy = ("固定预算研究保留所有未通过记录，继续仿真采集不代表晋级。"
              if report.get("policy") == "fixed-budget" else "逐站筛选模式下，未通过即停训复核。")
    label = "分叉前共同起点" if step == 1800 else _ARMS[report.get("arm", "legacy")][0]
    title = f"{trial} 组 · 第 {step:,} 轮 · {label}"
    panels = "".join(_panel(report, n, layouts) for n in _LEVELS)
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Toy T1 · {title}</title>
<style>
body{{max-width:960px;margin:auto;padding:4%;font:16px/1.7 system-ui,sans-serif;color:#1a3345;overflow-wrap:anywhere}}
h1,h2,h3,p{{margin:.45em 0}}h1{{font-size:clamp(24px,4vw,34px)}}h2{{margin-top:1.3em;font-size:21px}}
header{{padding:1em 1.2em;background:#f1f6f7;border-left:5px solid currentColor;color:{'#086857' if passed else '#98391c'}}}
article{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,380px),1fr));gap:1em 2em}}
h3{{display:flex;justify-content:space-between;align-items:baseline;color:#086857}}
small,footer{{font-size:14px;color:#4a6372}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;border-bottom:1px solid #dbe5e8;padding:.25em}}th:first-child{{text-align:left}}
thead{{background:#edf3f5}}footer{{margin-top:2em;border-top:1px solid #dbe5e8;padding-top:1em}}
@media(max-width:460px){{table{{font-size:clamp(12px,3.5vw,15px)}}}}
@media print{{body{{font-size:11px;padding:0}}article{{grid-template-columns:1fr 1fr}}section{{break-inside:avoid}}}}
</style></head><body><main><b>TOY / T1　地图与复训时长研究 · 纯学生仿真评估</b>
<header><h1>{title}　{result}</h1><p>{advice}</p><p>本次判定　<code>{text['decision']}</code></p>
<small>原第 1,800 轮结论保持不变　<code>{text['original_verdict']}</code></small></header>
{_map_study(report)}
{_landing_study(report)}
<h2>迁移前与当前的配对实测</h2>
<p>每档从种子 {text['seed']} 起固定 {layouts} 张布局，每图 {text['num_envs']} 个环境，标准起点，只计首次穿越。
两份权重均用确定性学生独立控制，逐步核对执行器延迟前的指令，教师指令为零。开启全强度物理随机化、V25 强视觉和 Mix I 附加扰动。</p>
<p>变化为当前减迁移前，率差用百分点。双降指同一布局的每局碰撞和平均峰力均降低。缺失值、净前进距离非正时的每米碰撞和基线为零时的降幅用 — 表示。</p>
<article>{panels}</article>
<p>轻碰达标要求到达、碰撞不超过 2 次且峰力不超过 60 N。后轮重碰率按后轮接触力超过 60 N 的回合占比计算。</p>
<h2>筛选条件与证伪标准</h2>
<p><b>{policy}</b>任一档退步即未通过。到达率或轻碰达标率下降超过 5 个百分点，跌倒率上升超过 2 个百分点，或前速下降超过 0.05 m/s，均算退步。
每局碰撞增加超过 0.1 次或平均峰力增加超过 5 N，且对应增幅超过 10%，也算退步。基线为零时只看绝对增量。</p>
<p>第 1,800、2,400、3,000 轮只查退步。第 6,000 轮起，24、48、80 玩具中至少两档须同时达到每局碰撞降低 ≥10%、平均峰力降低 ≥5%、后轮重碰率不升，且至少 6 张图双降。未达到则不支持稳定减碰假设。</p>
<h2>怎样区分地图和训练时长的影响</h2>
<p>前 1,500 轮含教师示范，第 1,800 轮仅积累 300 轮完全自主采样。{model}。
各路保持原 50,000 轮调度，检验更多自主接触反馈能否改善选点和执行。锚定依赖里程计，漂移可能造成历史障碍错位。</p>
<p>本页筛选对照是迁移前学生。{pairing}
若每米碰撞、峰力和后轮重碰没有跨图改善，或仅靠减速、提前跌倒减少接触，就不能认定地图带来收益。E 与 I 的起点和动作头不同，须分组判断。</p>
<p>训练按教师、确定性学生、PPO 探索学生分配环境。前 500 轮为 30% / 50% / 20%，第 501–1,500 轮为 10% / 50% / 40%，此后为 0% / 40% / 60%。
{supervision}训练每 12 张布局在全物理与强视觉占比目标 75% / 70% 和 100% / 100% 之间交替。
推理只用 ToF、IMU、关节、UWB 航点和内部历史，仿真结果不能替代真机验证。</p>
<footer>迁移前 SHA-256　<code>{text['source']}</code><br>当前 SHA-256　<code>{text['student']}</code>
<br>模型 · GPT-6（Codex）</footer></main></body></html>"""


def _record(report, n):
    """Keep raw fractions in CSV so a difference can be reproduced before rounding."""
    a, b, d = _level(report, n)
    keys = ("trial", "through", "policy", "may_continue", "decision", "original_verdict",
            "gpu", "original_student", "original_checkpoint",
            "seed", "layouts", "num_envs", "source", "student", "checkpoint", "code", "metrics_sha256")
    record = {key: report.get(key) for key in keys}
    record["arm"], record["map_mode"], record["field_rank"] = _map_config(report)
    if report.get("suite") == "fade":
        active = treatment(report["arm"], report["through"])
        record.update(action_profile=active.profile(report["trial"]), fade_distill=active.fade_version,
                      imitation_scale=report["health"].get("imitation_scale", 1.))
    record.update(toys=n, screen_passed=_status(report)[0], paired_wins=d.get("paired_wins"))
    for key in ("episodes", "goals", "gentle_goals", "falls", "wheel_hard_episodes", "first_dx_m",
                *(metric[1] for metric in _METRICS)):
        for prefix, row in (("base", a), ("current", b), ("delta", d)):
            value = row.get(key)
            if prefix == "delta" and key not in d and _number(a.get(key)) and _number(b.get(key)):
                value = b[key] - a[key]
            record[f"{prefix}_{key}"] = value if _number(value) else None
    for key in ("events_per_episode", "mean_peak_n"):
        record[key + "_reduction"] = d.get(key + "_reduction") if a.get(key) else None
    return record


def _cell(record, key, fmt, highlight=False):
    value, delta = record["current_" + key], record["delta_" + key]
    current = format(value, fmt) if _number(value) else "—"
    if fmt.endswith("%"):
        change = f"{delta * 100:+.2f}" if _number(delta) else "—"
    else:
        change = format(delta, "+" + fmt) if _number(delta) else "—"
    return f'<td class="{"focus" if highlight else ""}">{current}<small>{change}</small></td>'


def _entry(record):
    step, n = int(record["through"]), record["toys"]
    link = f'<a href="timeline-{step}.html">{step:,}</a>'
    status = "通过" if record["screen_passed"] else '<b class="failed">未通过</b>'
    cells = "".join(_cell(record, key, f".{digits}{'%' if count else 'f'}",
                          (n == 24 and key == "fall_rate") or
                          (n == 80 and key in ("events_per_episode", "gentle_goal_rate")))
                    for _, key, count, digits in _METRICS)
    wins = record["paired_wins"]
    sha = escape(str(record["student"]))
    return (f'<tr><th>{link}<small>{status}</small></th><th>{n}</th>{cells}'
            f'<td>{wins if _number(wins) else "—"} / {int(record["layouts"])}</td>'
            f'<td><code title="{sha}">{escape(str(record["student"])[:12])}</code></td></tr>')


def _index(latest, rows):
    trial = escape(str(latest["trial"]))
    title = f"{trial} 组 · {_ARMS[latest.get('arm', 'legacy')][0]}方案 · 50,000 轮研究"
    _, result, advice = _status(latest)
    policy = ("固定预算研究仅用于仿真诊断。未通过时仍可记录后续表现，不用于晋级。"
              if latest.get("policy") == "fixed-budget" else "逐站筛选，未通过即停训复核。")
    schedule = ("连续训练只在指定目标轮次评估。" if latest.get("continuous") else
                "计划检查第 1,800、2,400、3,000、6,000、12,000、24,000、36,000、50,000 轮。")
    headings = "".join(f"<th>{name}</th>" for name, *_ in _METRICS)
    body = "".join(_entry(row) for row in rows)
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Toy T1 · {title}</title>
<style>
body{{margin:auto;max-width:1420px;padding:3%;font:16px/1.6 system-ui,sans-serif;color:#1a3345}}
h1{{font-size:clamp(22px,4vw,34px);margin:.3em 0}}a{{color:#006759}}.failed{{color:#a43a1b}}
div{{overflow:auto;max-height:72vh}}table{{font-size:14px;width:100%;white-space:nowrap;border-spacing:0;font-variant-numeric:tabular-nums}}
th,td{{border-bottom:1px solid #dbe5e8;padding:.4em .65em;text-align:right}}
thead th{{position:sticky;top:0;background:#173949;color:white;z-index:2}}tbody tr:nth-child(4n+1)>*{{border-top:2px solid #688490}}
tbody th{{background:#f3f7f7}}th:first-child{{position:sticky;left:0}}thead th:first-child{{z-index:3}}
small{{display:block;color:#496273}}.focus{{background:#fff2d5;font-weight:600}}code{{overflow-wrap:anywhere}}
@media print{{@page{{size:landscape}}div{{max-height:none;overflow:visible}}table{{font-size:9px}}tr{{break-inside:avoid}}}}
</style></head><body><main><b>TOY / T1　实验记录</b>
<h1>{title}</h1><p><strong>最新完成第 {int(latest['through']):,} 轮　{result}</strong>　{advice}</p>
{_map_study(latest)}
{_landing_study(latest)}
{'<a href="landing.csv" download>landing.csv</a>　每站一行，按起摆次数统计比例。' if latest.get("health", {}).get("landing") else ''}
<p>{schedule}表中仅列已完成的检查。{policy}</p>
<p>各站使用同组迁移前权重作对照。判断分叉收益须另看同组、同轮次的配对结果。纯学生评估，物理与 V25 视觉均为全强度，保留 Mix I 附加扰动。
种子从 {int(latest['seed'])} 起，每档 {int(latest['layouts'])} 张图，每图 {int(latest['num_envs'])} 个环境。</p>
<p>点击轮次查看独立报告。上行为当前值，下行为当前减迁移前，率差用百分点。浅黄标出 24 玩具跌倒率及 80 玩具碰撞和轻碰达标率。
双降统计每局碰撞与平均峰力同时下降的布局。缺失值显示为 —。</p>
<div><table><thead><tr><th>轮次 / 筛选</th><th>玩具</th>{headings}<th>同图双降</th><th>学生 SHA-256 前缀</th></tr></thead>
<tbody>{body}</tbody></table></div>
<p><a href="experiments.csv" download>experiments.csv</a>　CSV 中比率与率差均用小数，包含完整权重摘要。arm 表示分叉方案，map_mode 和 field_rank 表示本站实际地图和扫掠评分开关。</p>
<small>迁移前 SHA-256　<code>{escape(str(latest['source']))}</code>　模型 · GPT-6（Codex）</small></main></body></html>"""


def _csv_safe(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def publish(out: Path, reports: list[dict]):
    """Replace only derived summaries after collecting a validated checkpoint prefix."""
    if not reports:
        return
    ordered = sorted(reports, key=lambda r: int(r["through"]))
    rows = [_record(report, n) for report in ordered for n in _LEVELS]
    page = _index(ordered[-1], rows)
    landing = [dict(trial=r["trial"], arm=r["arm"], through=r["through"], student=r["student"],
                    imitation_scale=r["health"]["imitation_scale"], **r["health"]["landing"]) for r in ordered
               if r.get("health", {}).get("landing")]
    files = {"experiments.csv": rows, "index.html": None}
    if landing:
        files["landing.csv"] = landing
    for filename, records in files.items():
        with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=out, delete=False) as tmp:
            if records is not None:
                writer = csv.writer(tmp)
                writer.writerow(records[0].keys())
                writer.writerows([_csv_safe(value) for value in row.values()] for row in records)
            else:
                tmp.write(page)
        Path(tmp.name).replace(out / filename)
