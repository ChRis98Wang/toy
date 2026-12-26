"""Offline, self-contained HTML companions to the frozen-weight comparison."""
from html import escape
import math


ARMS = {
    "legacy": ("旧版逐步采样", "每个控制步把已重采样的网格继续传下去。用它测量小凸起在运动中的信号衰减对落足的影响。"),
    "anchored": ("锚定地图", "历史证据随里程计整格平移，保留小数位移。每步重新生成读图视图，检验后方证据能否更好地保留。"),
    "anchored-no-rank": ("锚定地图 · 关闭扫掠评分", "保留候选风险头、支持过滤及时间风险输入，只取消候选点的地图扫掠代价，分离评分本身的贡献。"),
}
METRICS = (
    ("首次穿越回合", "episodes", ",.0f"), ("到达率", "goal_rate", ".2%"),
    ("无碰撞到达率", "clean_goal_rate", ".2%"), ("轻碰达标率", "gentle_goal_rate", ".2%"),
    ("摔倒率", "fall_rate", ".2%"), ("X 前速 · m/s", "first_forward_mps", ".3f"),
    ("事件 / 回合", "events_per_episode", ".3f"), ("事件 / 净 X 米", "events_per_net_x_m", ".3f"),
    ("平均峰力 · N", "mean_peak_n", ".2f"), ("后轮重碰回合率", "wheel_hard_rate", ".2%"),
    ("后腿重碰回合率", "rear_hard_rate", ".2%"), ("全图有证据格次", "observed_cells", ",.0f"),
    ("全图有证据格 Brier", "observed_cell_brier", ".5f"), ("后方全格 Brier", "rear_brier", ".5f"),
    ("后方证据覆盖率", "rear_observed_fraction", ".2%"), ("后方近玩具格次", "rear_near_cells", ",.0f"),
    ("后方近玩具覆盖率", "rear_near_coverage", ".2%"),
)
COUNTS = dict(goal_rate="goals", clean_goal_rate="clean_goals", gentle_goal_rate="gentle_goals",
              fall_rate="falls", wheel_hard_rate="wheel_hard_episodes", rear_hard_rate="rear_hard_episodes")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _cell(row, key, fmt):
    value = row.get(key)
    if key == "wheel_hard_pp" and _number(row.get("wheel_hard_rate")):
        value = row["wheel_hard_rate"] * 100
    if value is None and key in COUNTS:
        n, hits = row.get("episodes"), row.get(COUNTS[key])
        if _number(n) and n > 0 and _number(hits):
            value = hits / n
    return f"<td>{format(value, fmt) if _number(value) else '—'}</td>"


def _table(columns, metrics):
    heads = "".join(f"<th>{escape(name)}</th>" for name, _ in columns)
    rows = []
    for title, key, fmt in metrics:
        cells = "".join(_cell(data, key, fmt) for _, data in columns)
        rows.append(f"<tr><th>{title}</th>{cells}</tr>")
    return (f"<div><table><thead><tr><th>指标</th>{heads}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div>")


def _page(data, mode):
    modes = [mode] if mode else list(ARMS)
    title = ARMS[mode][0] if mode else "同权重三组对照"
    seeds = "、".join(escape(str(seed)) for seed in data.get("seeds", []))
    protocol = (f"每图 {escape(str(data.get('num_envs', '—')))} 个环境，布局种子 {seeds or '—'}。"
                "同一学生快照，标准起点，物理与 V25 视觉全强度随机化，保留 Mix I 附加扰动。"
                "仅统计各环境第一次自主穿越。策略分岔后，传感器读数会随轨迹改变。")
    content = [f"<p>{protocol}</p><code>SHA-256 · {escape(str(data.get('sha256', '—')))}</code>"]
    status = ("已逐布局核对学生控制步数，教师指令为 0。三种地图模式均为显式评估设置。"
              if data.get("student_only_verified") is True else "历史结果没有逐指令核验记录。")
    content.append(f"<p>{status}</p>")
    content.extend(f"<p><b>{ARMS[m][0]}</b>　{ARMS[m][1]}</p>" for m in modes)
    levels = data.get("levels", {})
    labels = {"48": "48 玩具", "80": "80 玩具"}
    if mode:
        columns = [(label, levels.get(n, {}).get("summary", {}).get(mode, {})) for n, label in labels.items()]
        content.append(_table(columns, METRICS))
    else:
        for n, label in labels.items():
            level = levels.get(n, {})
            columns = [(ARMS[m][0], level.get("summary", {}).get(m, {})) for m in modes]
            content.extend([f"<h2>{label}</h2>", _table(columns, METRICS)])
            changes = [("锚定减旧版", level.get("anchored_minus_legacy", {})),
                       ("锚定开评分减关评分", level.get("rank_on_minus_off", {}))]
            content.append(_table(changes, (("后轮重碰率差 · 百分点", "wheel_hard_pp", "+.2f"),
                                             ("事件 / 回合差", "events_per_episode", "+.3f"),
                                             ("平均峰力差 · N", "mean_peak_n", "+.2f"),
                                             ("事件与平均峰力均下降的布局数", "paired_wins", ".0f"))))
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>风险地图 · {title}</title>
<style>body{{max-width:920px;margin:auto;padding:4%;font:16px/1.65 system-ui,sans-serif;color:#183040}}
b,h2,code{{color:#08685d}}code{{overflow-wrap:anywhere}}div{{overflow:auto;margin:1em 0 2em}}
table{{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;padding:6px 11px;border-bottom:1px solid #dae5ea}}th:first-child{{text-align:left}}
thead{{background:#12384b;color:white}}tbody tr:nth-child(even){{background:#eff7f6}}
@media print{{body{{font-size:11px}}h2,table{{break-after:avoid}}tr{{break-inside:avoid}}}}</style>
<main><b>TOY / T1　自主评估</b><h1>风险地图 · {title}</h1>{''.join(content)}
<h2>怎样判读</h2>
<p>先核对到达率、摔倒率和前速。减速或提前结束会减少碰撞机会。轻碰达标要求到达、事件不超过两次、峰力不超过 60 N。重碰回合按超过 60 N 计一次，后腿统计含后轮，两者有交集。净 X 进度非正时每米指标留空。</p>
<p>新帧时刻按格次加权。全图仅取有证据格，后方全格取机身后方 x &lt; 0 的全部格，未知格按 0.5 计。近玩具格按仿真风险标签大于 0.7 划定。Brier 越低表示与空间软标签越接近，覆盖率变化会影响比较。缺失或无有效分母显示为 —。</p>
<p>若后方覆盖改善却没有跨布局减少后轮重碰和事件，应复查落足评分与执行误差。仿真标签仅供评估，学生使用 ToF、IMU、关节、航点和内部历史。这些结果不构成真机验证。</p></main></html>"""


def write_reports(out, result):
    """Only write after the paired JSON has passed the simulator and protocol checks."""
    for mode in (None, *ARMS):
        path = out / f"{mode or 'paired'}.html"
        with path.open("x", encoding="utf-8") as stream:
            stream.write(_page(result, mode))
