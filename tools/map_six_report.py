"""Build the six-GPU registry from completed station reports, without importing the runner."""
import csv
import fcntl
import io
import json
import math
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile


_STEPS = (1800, 2400, 3000, 6000, 12000, 24000, 36000, 50000)
_ARMS = ("legacy", "anchored", "anchored-no-rank")
_PAIRS = (("anchored", "legacy", "锚定 − 旧版"), ("anchored-no-rank", "anchored", "关评分 − 开评分"))
_RATES = dict(goal_rate="goals", gentle_goal_rate="gentle_goals", fall_rate="falls",
              wheel_hard_rate="wheel_hard_episodes")
_METRICS = (*_RATES, "events_per_episode", "mean_peak_n", "events_per_net_x_m", "first_forward_mps")
_FIELDS = ("trial", "through", "arm", "reference", "toys", *_METRICS, "paired_wins", "layouts", "num_envs",
           "seed", "policy", "original_checkpoint", "code", "student", "reference_student")


def _load(path, trial, arm, step):
    if not path.exists():
        return None
    try:
        r = json.loads(path.read_text(encoding="utf-8"))
        if (r["trial"] == trial and r["arm"] == arm and r["through"] == step
                and r["policy"] in ("screened", "fixed-budget")
                and all(type(r[k]) is int and r[k] > 0 for k in ("num_envs", "layouts"))
                and type(r["seed"]) is int and r["seed"] >= 0 and type(r["through"]) is int
                and all(isinstance(r[k], str) and r[k] for k in ("original_checkpoint", "code"))
                and isinstance(r["current"], dict)):
            return r
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {}  # Incomplete, unreadable or filed under the wrong arm.


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def _values(report, level):
    data = report["current"][level]
    n = data["episodes"]
    if n != report["num_envs"] * report["layouts"]:
        raise ValueError("Episode count mismatch")
    values = {k: data.get(k) for k in _METRICS}
    for key, count in _RATES.items():
        if not _finite(data[count]) or not 0 <= data[count] <= n:
            raise ValueError("Invalid episode count")
        values[key] = data[count] / n
    if not all(_finite(values[k]) and values[k] >= 0 for k in ("events_per_episode", "mean_peak_n")):
        raise ValueError("Invalid contact data")
    return values


def _wins(a, b, level):
    # Physical GPU variation can affect reference rollouts. Compare both observed values directly.
    if not a.get("source") or a.get("source") != b.get("source"):
        return None
    def observed(r):
        rows = r["by_layout"][level]
        pairs = {v["seed"]: (v["observed_events"], v["observed_peak_n"]) for v in rows}
        if (len(rows) != r["layouts"] or pairs.keys() != set(range(r["seed"], r["seed"] + len(rows)))
                or not all(_finite(x) for pair in pairs.values() for x in pair)):
            raise ValueError("Unpaired layouts")
        return pairs

    try:
        x, y = observed(a), observed(b)
        return sum(x[s][0] < y[s][0] and x[s][1] < y[s][1] for s in x)
    except (KeyError, TypeError, ValueError):
        return None


def _compare(a, b, level):
    x, y = _values(a, level), _values(b, level)
    row = {k: a.get(k) for k in _FIELDS}
    row.update(reference=b["arm"], reference_student=b.get("student"), toys=int(level),
               paired_wins=_wins(a, b, level))
    for k in _METRICS:
        row[k] = x[k] - y[k] if _finite(x[k]) and _finite(y[k]) else None
    return row


def _line(row, label):
    def cell(k):
        value = row[k]
        if value is None:
            return "—"
        return f"{100 * value:+.2f}" if k in _RATES else f"{value:+.3f}"

    cells = "".join(f"<td>{cell(k)}</td>" for k in _METRICS)
    wins = "—" if row["paired_wins"] is None else f"{row['paired_wins']} / {row['layouts']}"
    return f"<tr><th>{row['through']:,}</th><th>{label}</th><td>{row['toys']}</td>{cells}<td>{wins}</td></tr>"


def _trial(out, trial, records):
    registry, lines, warnings = [], [], []
    for step in _STEPS:
        reports, cells = {}, []
        for arm in _ARMS:
            path = Path(f"{trial}-{arm}") / f"timeline-{step}.json"
            r = reports[arm] = _load(out / path, trial, arm, step)
            label = "待记录" if r is None else "记录异常"
            if r:
                passed = r.get("screen_passed")
                label = "通过" if passed is True else "未通过" if passed is False else "已记录"
                if type(r.get("gpu")) is int:
                    label = f"GPU {r['gpu']} · {label}"
                page = path.with_suffix(".html")
                if (out / page).is_file():
                    label = f'<a href="{page.as_posix()}">{label}</a>'
            cells.append(f"<td>{label}</td>")
        registry.append(f"<tr><th>{step:,}</th>{''.join(cells)}</tr>")
        if step == 1800:
            continue
        for arm, ref, label in _PAIRS:
            a, b = reports[arm], reports[ref]
            if not a or not b:
                continue
            keys = ("original_checkpoint", "original_student", "code", "source", "source_iteration",
                    "teacher", "robot", "mesh", "seed", "layouts", "num_envs", "policy")
            mismatched = [k for k in keys if a.get(k) != b.get(k)]
            if mismatched:
                warnings.append(f"{step:,} 轮 {label} 未比较，{', '.join(mismatched)} 不一致")
                continue
            for level in ("16", "24", "48", "80"):
                try:
                    row = _compare(a, b, level)
                except (TypeError, ValueError, KeyError):
                    warnings.append(f"{step:,} 轮 {label} 缺少 {level} 玩具有效结果")
                    continue
                records.append(row)
                lines.append(_line(row, label))
    note = "。".join(warnings)
    return f"""<h2>{trial} 组</h2><div><table><thead><tr><th>轮次</th><th>旧版</th><th>锚定开评分</th>
<th>锚定关评分</th></tr></thead><tbody>{''.join(registry)}</tbody></table></div>
<p role="status">{escape(note)}</p><h3>同轮次配对差值</h3>
<div><table><thead><tr><th>轮次</th><th>方向</th><th>玩具</th><th>到达率</th><th>轻碰达标率</th>
<th>跌倒率</th><th>后轮重碰率</th><th>碰撞 / 局</th><th>峰力 N</th><th>碰撞 / 净米</th>
<th>前速 m/s</th><th>同图双降</th></tr></thead><tbody>{''.join(lines)}</tbody></table></div>
{'' if lines else '<p>暂无可配对的分叉后结果。</p>'}"""


def _replace(path, content):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="", delete=False) as tmp:
        tmp.write(content)
    Path(tmp.name).replace(path)


def publish(out: Path):
    """Serialize discovery as well as replacement so concurrent writers cannot publish stale scans."""
    with (out / ".map-six-report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = []
        sections = "".join(_trial(out, trial, rows) for trial in ("E", "I"))
        page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Toy T1 · 六卡地图实验</title>
<style>body{{max-width:1280px;margin:auto;padding:3%;font:16px/1.65 system-ui,sans-serif;color:#173949}}
h1{{font-size:clamp(23px,4vw,34px)}}a,h2{{color:#006759}}div{{overflow:auto;max-height:65vh}}
table{{width:100%;border-spacing:0;font:14px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums;white-space:nowrap}}
td,th{{text-align:right;padding:.4em .75em;border-bottom:1px solid #dbe5e8}}
thead th{{position:sticky;top:0;background:#173949;color:white}}tbody tr:nth-child(even){{background:#edf5f4}}
[role=status]{{color:#903b18}}small{{color:#426175}}</style>
<main><h1>六卡地图实验 · E 与 I</h1>
<p>同组的三路从第 1,800 轮同一旧版快照分叉。该站只登记起点，第 2,400 轮起比较。
点击各路结果查看独立报告。通过与否按各路对迁移前学生的筛选记录，固定预算下未通过仍可采集仿真数据。</p>
<p>锚定减旧版检验更新方式，锚定关评分减锚定开评分检验去掉扫掠代价的效果。率差用百分点，
同图双降统计前者的每局碰撞与平均峰力均低于后者的布局数。缺测用 — 表示。减速和提前跌倒都可能减少接触。
各路独立续训，差异包含学习过程的影响，不能据此认定单次换图有效或通过真机验收。</p>
<a href="comparisons.csv" download>comparisons.csv</a>　CSV 中率差用小数。
{sections}<small>模型 · GPT-6（Codex）</small></main></html>"""
        data = io.StringIO(newline="")
        writer = csv.DictWriter(data, fieldnames=_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                             else v for k, v in row.items()})
        _replace(out / "comparisons.csv", data.getvalue())
        _replace(out / "index.html", page)
