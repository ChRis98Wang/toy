"""Generate offline design notes for the six experiments, separately or in one book."""

import argparse
from dataclasses import dataclass
from html import escape
from pathlib import Path


@dataclass(frozen=True)
class Experiment:
    gpu: int
    name: str
    question: str
    compare: str
    history: str
    hypothesis: str
    treatment: str
    tradeoff: str
    verify: str
    reject: str

    @property
    def fade(self):
        return self.name.endswith("-fade")

    @property
    def single(self):
        return "single-lock" in self.name

    @property
    def anchored(self):
        return "anchored" in self.name

    @property
    def family(self):
        return self.name[0]


EXPERIMENTS = (
    Experiment(
        5, "I-legacy", "只延长训练，学生能自己学会轻落吗？", "同一 I 学生 · 分叉前",
        "原 I 训练到 1,800 轮，80 玩具的到达率比迁移前提高 8.07 个百分点，轻碰达标仍为 0%。"
        "24 玩具跌倒从 11/384 局升到 20/384 局，已越过原有退步线。",
        "先量出多训练两轮完整布局周期的收益。若原策略仍在进步，其他分支必须在同轮次超过它，才能把收益归给改动。",
        "沿用原图、扫掠扣分和全部关节修正路径。起摆选出的点决定条件动作，但训练仍要求贴近教师计划。"
        "保留这处张力，给另外四个 I 实验提供同起点、同预算的标尺。",
        "反复重采样可能抹掉旧观测。多个动作分支也可能给同一条腿不同方向的修正。"
        "这一组保留两种因素，单看它无法区分原因。",
        "先复测 1,800 轮，再对齐 2,400 轮。盯住 24 玩具的跌倒分子和分母，以及 48、80 玩具的每净米碰撞和平均峰力。"
        "逐布局核对速度，防止停步或提前出界造成事件数下降。",
        "若高密度档到达率继续上升，碰撞和峰力却没有同步改善，就缺乏只延长训练的依据。"
        "先对照 3 号的动作路径和 6 号的历史地图。",
    ),
    Experiment(
        3, "I-single-lock", "让落点修正只走一条路径，脚能踩得更准吗？", "GPU 5 · I-legacy",
        "原 I 的 24 玩具跌倒增加了 2.34 个百分点。最终关节动作同时叠加落足记忆、时序风险和锁点修正，"
        "总效果难以归给单个落点。现有事故统计无法证明这三路相互干扰。",
        "将空间修正集中到一个起摆锁点。如果其他两路在摆动中抵消了已选动作，简化后落足执行误差和碰撞应一起下降。",
        "沿用旧图和扫掠评分。关闭记忆与时序风险直接加到关节的两路修正，保留其观测与辅助学习。"
        "基础步态仍在。每腿只用同一个锁点驱动条件修正，摆动中依靠里程计更新该点相对机身的位置。",
        "近距离新障碍出现时，少了即时修正机会。里程计漂移或较低的锁点置信度会削弱唯一的空间修正。"
        "两条旁路一起关闭，只能判断组合效果。",
        "对齐 5 号的地图、教师权重和扫掠项，比较首次触地、后轮重碰和跌倒。"
        "先核对分叉前复测一致，再看追加训练后的差值。仅有这两站时，结构切换与适应训练的效果不能拆开。",
        "若落点更稳定而 48、80 玩具峰力或跌倒上升，单一锁点可能缺少必要的纠错能力。"
        "再逐路恢复记忆和时序残差，查清哪一路有用。",
    ),
    Experiment(
        4, "I-single-lock-fade", "换一个安全落点后，还该把脚拉回教师点吗？", "GPU 3 · I-single-lock",
        "旧目标按实际触地与教师点的距离扣分。举例说，学生选中另一个安全点，恰好踩中，但与教师点相距 6 cm，"
        "单腿仍扣 0.04 × 6/5 = 0.048。这个算例只说明目标可能冲突，实际发生频次待测。",
        "保留单一锁点，逐步减弱对教师动作的追随，同时让学生承担选点和执行的后果。"
        "只要自选点可行，偏离教师就不单独构成新的落地扣分。",
        "3 号的旧图、扫掠评分和单路条件动作全部保留。分叉后立即切换落地参照，模仿系数另按累计轮次递减。"
        "在同一批首次触地中同时记录学生点、教师点与实际点，检验是否真的学会另一种落足。",
        "关节模仿减弱也可能损失步态稳定性。若支持点稀少，学生即使跟住唯一候选也没有学到选择能力。"
        "与 3 号的差值包含目标切换和渐退两项共同作用。",
        "先确认有效自选落地覆盖率。对同一批样本比较执行误差、教师偏差和两计划间距。"
        "若学生偏离教师却能踩准自己的点，还要看到重碰和每米碰撞同步下降。",
        "若学生只把脚落得更准，却选了更危险的点，或只是可配对样本大量流失，不能判定自主落足有效。"
        "将只改奖惩和只改模仿拆开验证。",
    ),
    Experiment(
        6, "I-anchored", "保留原始观测，后轮还能读到走过的地面吗？", "GPU 5 · I-legacy",
        "此前 I 同权重切图，80 玩具每局碰撞从 23.15 降到 22.69，平均峰力从 449.98 降到 444.08 N。"
        "锚定图后轮重碰回合率仍达 98.18%，轻碰达标为 0%。每种模式 384 局，只测了冻结快照。",
        "曾被 ToF 看见的边界会在走过后离开视野。保留原始栅格证据，可能让后轮扫掠代价更早区分擦边点和可落点。",
        "以局部锚点保存历史证据。机器人移动时更新相对位姿，越过栅格后整格移位。"
        "每步只投影当前读图，不把读图反复写回。保留原有候选、扫掠权重、关节旁路和教师落地目标。",
        "旧的错误观测也会保留更久。里程计偏差会让风险边界错位，额外栅格状态还会增加显存用量。"
        "候选都相似时，更清晰的地图也可能不改变排序。",
        "先用 5 号分离训练时长，再按图比较左右后轮重碰率、峰力和每净米碰撞。"
        "区分整条后腿与轮子本体。若能看见更多历史点，检查这些点是否确实改变了起摆选择。",
        "若地图留存改善而后轮重碰未降，或仅靠降速取得低峰力，优先检查扫掠测量和候选可用性，"
        "暂缓扩大地图或记忆库。",
    ),
    Experiment(
        7, "I-anchored-fade", "更持久的地图能否支持学生独立挑点？", "GPU 6 · I-anchored",
        "此前 I 的冻结快照在 80 玩具下启用锚定图与关闭扫掠评分分别为 22.69 和 22.90 次碰撞/局，"
        "两种模式轻碰达标率均为 0%。这只能提示评分差距小，未回答改变学习目标后是否有用。",
        "地图给出几种可行选择时，教师的单点偏好可能限制探索。保留几何风险监督，让真实冲击决定哪些选择值得重复。",
        "保留 6 号的锚定图、记忆与时序两条关节修正、扫掠评分。"
        "渐退教师目标，按学生锁定点核对首次触地。若锁点在机身下方已不可见，训练仍需按起摆时的同一点结算。",
        "准确执行坏点也会发生碰撞。几何可行性不足以覆盖摆动擦碰和后轮拖扫，必须保留实际碰撞代价。"
        "与 4 号相比同时换了地图和动作分支，无法单独归因。",
        "先与 6 号逐图配对。再比较 7 对 6 和 4 对 3 的改善方向是否一致。"
        "特别检查安全点覆盖率、未观测比例、执行偏差与后轮重碰，防止只在容易的点上表现好。",
        "若两计划明显分离但后轮重碰、跌倒或冲击上升，自主选点尚未转化成安全收益。"
        "先排查陈旧证据与实测冲击的对应关系。",
    ),
    Experiment(
        1, "E-anchored", "摆腿计划和地图同时修正动作，能否减轻冲击？", "同一 E 学生 · 分叉前",
        "此前 E 同权重切图，80 玩具到达率从 88.28% 升到 90.62%，每局碰撞从 22.62 增至 23.61，"
        "平均峰力从 425.73 升到 443.07 N。每种模式 384 局，轻碰达标率均为 0%。这是旧快照结果。",
        "E 额外保存摆腿计划。给它相同的适应时间，检查它能否消化新地图、保留到达能力并把冲击降下来。",
        "从 E 自己的第 1,800 轮存档恢复。锚定图参与候选评分，选点偏移经方向映射生成关节修正。"
        "另一条摆腿计划路径在起摆时保存计划，摆动中继续修正。保留记忆、时序风险和全部教师监督。",
        "两个空间目标可能不同步。本套六卡没有并行 E 旧图续训，观察到的变化还包含继续训练的影响。"
        "E 与 I 的权重来源不同，直接比较到达率不能挑出更好的地图。",
        "复核 E 的分叉前记录与分叉后各站。优先看 80 玩具的每米碰撞和峰力，"
        "用摆腿计划偏差及关节修正改善量解释变化。若要分离换图和适应过程，需补测刚切换地图、尚未更新的模型。",
        "若到达率升高而碰撞与峰力恶化，额外计划路径的价值仍未得到支持。"
        "下一步应从同一 E 存档补跑旧图对照。",
    ),
)

STYLE = """
*{box-sizing:border-box}html{scroll-padding-top:12px;background:#edf2f2;color:#132b3c;
font:16px/1.76 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}
body{max-width:1130px;margin:auto;padding:20px}a{color:inherit;text-decoration:none}
a:hover,summary:hover{color:#17776c}a:focus-visible,summary:focus-visible{outline:3px solid #ca7100}
p,figure,h1,h2,h3{margin:0}p+p{margin-top:9px}
header,article,nav a{border:1px solid #d5e0e0;border-radius:16px;background:white}
header{background:#102e42;color:#fff;padding:34px 40px;position:relative;overflow:hidden}
header:after{content:"";position:absolute;right:-110px;top:-160px;width:460px;height:460px;
border-radius:100%;background:repeating-radial-gradient(circle,#91edcc27 0 1px,transparent 2px 27px)}
header>*{position:relative;z-index:1}header p{max-width:780px;color:#d9ebef}
small,.stat{display:block;color:#12695c;font-size:13px;font-weight:700;letter-spacing:.04em}
header small{color:#98ebce}h1{font-size:clamp(26px,4vw,40px);margin:7px 0;line-height:1.35}
nav,.pair,.route,.timeline{display:grid;gap:12px;margin:17px 0;grid-template-columns:repeat(3,1fr)}
nav a{padding:16px;box-shadow:0 3px 4px #16334206}
nav a:hover{border-color:#17776c}nav b,h2{display:block;font:700 21px/1.5 system-ui,sans-serif}
nav span,figcaption,.note,footer{font-size:14px;color:#4a6270}
article{padding:28px 36px;margin-top:22px}
article:target{border-color:#0f8271}article h2{font-size:clamp(22px,3vw,29px);margin:8px 0 14px}
.tag{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}
.tag b,.tag span{font-size:14px;color:#136a60;background:#e5f4ed;padding:4px 11px;border-radius:7px}
.tag span{background:#edf1f7;color:#364d6c}
.pair{grid-template-columns:repeat(2,minmax(0,1fr));gap:22px}
.pair>div{border-top:1px solid #d6e0e4;padding-top:10px}
h3{font-size:17px;margin:0 0 5px}figure{padding:17px 19px;background:#f2f6f7;border-radius:10px;margin:15px 0}
.route{grid-template-columns:repeat(4,1fr);gap:20px;margin:10px 0}
.route div{border-top:3px solid #65869b;padding-top:6px;position:relative;font-size:14px}
.route div:not(:last-child):after{content:"→";position:absolute;right:-17px;top:3px;color:#557183}
.route div b{font-size:16px;display:block}.route .active{border-color:#07826f;color:#08584f}
.trainer{grid-template-columns:repeat(3,1fr)}.trainer div{border-color:#b57830}
.proof{background:#fff6e8;color:#643f16;border-radius:10px;padding:12px 16px;font-size:15px}
.timeline{grid-template-columns:repeat(4,1fr);background:#12354c;color:white;border-radius:10px;padding:13px 17px}
.timeline span{font-size:13px;min-width:0}.timeline b{display:block;color:#9be3ce;font-size:23px}
details{margin-top:12px;border:1px solid #d4dfe3;border-radius:8px;padding:0 14px}
details p,details li{font-size:15px}details[open]{padding-bottom:13px}
summary{padding:10px 0;font-weight:700;cursor:pointer}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#132f43;color:#ecfffa;border-radius:8px;padding:13px;font-size:14px}
code{overflow-wrap:anywhere;font-size:14px;color:#125b54}footer{margin-top:16px}
@media(max-width:850px){nav{grid-template-columns:1fr 1fr}.route,.timeline{grid-template-columns:1fr 1fr}
.route div:nth-child(2):after{display:none}article,header{padding:21px}}
@media(max-width:620px){body{padding:9px}.pair,nav,.route{grid-template-columns:1fr;gap:9px}
.route div:after{display:none}article,header{padding:16px}figure{padding:12px}
h2,nav b{overflow-wrap:anywhere}.tag b,.tag span{font-size:13px}nav a{padding:10px 14px}}
@media print{html{background:white;font-size:10pt}body,article{padding:0}header,article,nav a{border:0}
article{break-before:page}figure,.pair,.proof,.timeline,details{break-inside:avoid}
details>*,details:not([open])>*{display:block}*,header small,.timeline b{color:#132b3c!important}
pre{border:1px solid #777}footer{display:none}}
"""


def pair(a, text_a, b, text_b):
    return (f'<div class="pair"><div><h3>{a}</h3>{text_a}</div>'
            f'<div><h3>{b}</h3>{text_b}</div></div>')


def route(items, *, training=False):
    mode = "route trainer" if training else "route"
    boxes = "".join(
        f'<div class="{style}"><b>{label}</b>{copy}</div>' for label, copy, style in items
    )
    return f'<div class="{mode}">{boxes}</div>'


def network(exp):
    if exp.single:
        final = "基础动作 + 锁点修正"
        decoder = ("四腿共用 48→32→3 解码器。每腿输入 32 维特征、9 维关节历史、2 维相位与 5 维锁点信息。"
                   "每关节修正上限 0.12 rad，再乘置信度和相位门。旁路不直接干预关节。")
    elif exp.family == "I":
        final = "基础动作 + 锁点、记忆与时序修正"
        decoder = ("每腿用 32 维特征、9 维关节历史、2 维相位和 5 维锁点信息，"
                   "共用 48→32→3 网络，修正上限 0.12 rad，再乘置信度和相位门。记忆和时序分支也能修正关节。")
    else:
        final = "基础动作 + 方向、计划、记忆与时序修正"
        decoder = ("E 用锁点相对名义点的偏移方向映射出三关节修正，上限 0.05 rad。"
                   "额外的摆腿计划头保存自身目标，另行生成修正。两路都叠加在基础控制上。")
    grid = ("42×42 锚定缓存，整格移动，按需读出 32×24 风险图" if exp.anchored
            else "32×24 旧图，按每次估计位移和转角重采样历史观测")
    graph = route((
        ("① 同步感知", "ToF 图像、关节、IMU、UWB 相对航点与时间戳", ""),
        ("② 两类记忆", "FMN 行为历史与逐腿 ToF 证据并行更新。" + grid, "active" if exp.anchored else ""),
        ("③ 起摆选点", "每腿 7×7 候选，筛除无支持点，再按风险与偏好锁定一个点", ""),
        ("④ 关节控制", final + "。限位后输出 12 个绝对关节目标", "active"),
    ))
    return f'''<figure><h3>{exp.name} · 学生闭环</h3>{graph}
<figcaption>{decoder}</figcaption></figure>
<details><summary>展开本实验的传感器、记忆库与逐腿评分</summary>
<p><b>时间对齐。</b>10 Hz ToF 为 288×190 光轴深度，视场 112°×82°，量程 0.25–6 m。
50 Hz 控制器读入角速度、重力方向、关节角与角速度、机身水平系相对航点和航向信息。
相位、上一指令及记忆由学生维护。0.5 m/s 下 80 ms 延迟对应 4 cm 前移，超过一格候选间距，
所以需要估计从曝光到控制时刻的位移。</p>
<p><b>记忆分工。</b>卷积编码深度图，GRU 里程计估计平移与偏航增量，FMN 的 Transformer-XL 读取 40 个近期与
160 个长期记忆位。逐腿空间记忆保留 24 帧、每帧至多 16 条点证据，有效期 2.4 s。
各足独立从四个象限读支持与禁落信息。风险图利用地面起伏、支持、年龄和观测掩码估计空间风险。</p>
<p><b>49 选 1。</b>以名义落点为中心，纵横间距 3 和 2.5 cm。仅在可见支持集合内比较偏好、足迹风险、观测支持和扫掠代价。
候选分数为偏好加支持度的对数，减去 2 倍足迹风险 logit 的 softplus 和 1.5 倍地图代价。前足检查落点附近，后轮从当前轮心到候选沿平面取 21 点，按 65% 最大风险和 35% 平均风险合并，兼顾局部尖峰与持续危险。
这条线段近似无法覆盖真实三维摆动。没有可靠支持时，锁点修正为零，其余动作通道仍工作。</p>
<p><b>两类风险。</b>空间风险参与候选排序。时序预测按腿估计 40、80、120、200 ms 窗口内的接触与重碰概率。
判断预测是否有用，要同时看真实重碰和碰撞频率，不能由实测率与预测率接近直接推断。</p>
</details>'''


def objective(exp):
    imitation = "渐退教师标签" if exp.fade else "保留教师标签"
    reference = "安全自选点" if exp.fade else "教师计划点"
    graph = route((
        ("生成训练样本", "学生在自己的状态上执行。冻结教师在相同状态下计算参考动作与计划。", ""),
        (imitation, "监督关节、动作变化、正运动学轨迹和计划。地形、风险与里程计单独学习。", ""),
        ("探索回合更新 PPO", f"按进度、终止、碰撞和首次触地结算。落地参照取{reference}。", "active" if exp.fade else ""),
    ), training=True)
    intro = f'''<figure><h3>{exp.name} · 一轮怎样训练</h3>{graph}
<figcaption>冻结教师为 Trot Precision 第 22,408 轮。续训阶段教师实控为 0%，约 40% 环境由确定性学生执行，
60% 由探索学生执行。只有探索组参与 PPO。分组按整回合保持。</figcaption></figure>'''
    if not exp.fade:
        return intro + '''<p><b>本组保持教师模仿系数 1。</b>学生自己选点，首次有效支撑仍以实际触地与教师计划的距离计费。
每腿扣 0.04 × min（距离 / 5 cm，2）。即使学生踩中了另一个安全点，也可能因此扣分。该组保留原目标，便于比较。</p>'''
    return intro + '''<p><b>分叉即刻更换落地参照，模仿权重按累计轮次线性渐退。</b>
原存档此前使用原目标。下列数值代表监督损失的倍率。基于本次分叉，首个更新约为 0.42。</p>
<div class="timeline"><span>第 1,801 轮<b>≈ 0.42</b>切换落地目标</span><span>第 2,400 轮<b>0.26</b>第一次复核</span>
<span>第 3,000 轮<b>0.10</b>低权重复核</span><span>第 6,000 轮起<b>0.00</b>退出教师模仿</span></div>
<p>完整曲线在 500、1,500、3,000、6,000 轮分别取 1、0.5、0.1、0，区间线性插值。降低关节、增量、教师足端轨迹、
计划与候选排序的模仿损失。保留几何安全、地形、里程计、风险和 PPO 的原权重。渐退让学生先保留已学会的步态，再扩大自主空间。
日志中 <code>imitation_scale</code> 是实际倍率，<code>landing_target_source</code> 记录落地参照。原始分项继续记录。教师目标退出后，仍会计算教师诊断。节点是待验证的实验设定。</p>
<p><b>怎样认定踩准。</b>记学生起摆锁定点为 S、教师计划点为 T、实际首次触地为 A。训练时将 S 一次变换到世界系并固定，
禁止用后续漂移改写目标。可见、有效且足迹安全时，首次落地每腿扣 0.04 × min（|A−S| / 5 cm，2）。
可见但选中危险点时，起摆一次扣 0.08，相当于最大落地偏差代价。无法观测时跳过自选点监督，实际碰撞代价照常保留。</p>
<p>首次实际支撑的误差还会按执行延迟分摊给影响落地的相邻指令，残差修正截断到 2 cm。
尚未触地或恰好按计划触地时，保留对 S 的指令落地近似损失。若已经提前触地，原定触地时刻不再追加位置拉回。</p>'''


def controls(exp):
    return f'''<details><summary>核对自主落足的样本与分母 · 六组同口径</summary>
<p>六组续训都记录这套诊断，只有 4、7 号把自选目标用于训练。记实际首次触地为 A、学生起摆锁点为 S、教师计划为 T。前足按圆形足迹、后轮按有方向的矩形验证选点。要求 ToF 支持和锁点置信度有效。
离地后取第一次支撑上升沿，避免弹跳重复收费。跨采样段保留锁点，换图时清空。坐标真值与安全标签只在训练端使用。</p>
<p>检查 <code>student_landing_lift_count</code> 及同前缀的 <code>safe_count</code>、
<code>unsafe_count</code>、<code>unseen_count</code>。将 <code>student_landing_observed_count</code> 与
<code>student_landing_error_cm</code> 一起读。不同采样段可能跨越一次摆动。各组 <code>landing.csv</code> 按最近 600 轮有效次数加权，训练样本含确定性和探索学生，不替代纯学生评估。</p>
<p>仅在两套参照都合格的样本中，用 <code>landing_paired_count</code> 核对
<code>landing_paired_as_cm</code>（执行偏差）、<code>landing_paired_at_cm</code>（偏离教师）、
<code>landing_paired_st_cm</code>（计划分歧）。无样本时误差缺失。三个均值不构成逐次事件的因果证明。</p></details>
<details><summary>展开教师打标、PPO 和实际碰撞代价</summary>
<p><b>谁给标签。</b>教师在 80 玩具上训练，步频 3.2 Hz，支撑相 60%，自适应指令上限 1 m/s。
FPM 用 56 维状态预测各腿扫描中心，教师读取各足 9×9 局部高程，规划可达点并用逆运动学生成参考，
再加策略网络的关节补偿。蒸馏时仅用冻结网络提供训练参考。教师训练用的世界模型不进入学生推理。</p>
<p><b>谁改变策略。</b>确定性学生取最高分，探索学生在有支持的点中抽样，并探索连续关节动作。
重放复用选点与锁点状态。PPO 用起摆候选的类别对数概率和关节高斯对数概率共同更新。
仅一个可行点时没有候选间选择梯度。监督学习依然可改进感知和执行。</p>
<p><b>冲击如何计费。</b>延续 impact_v3。除基础回报和落地项，单控制步全身对玩具峰力超过 60 N 扣 0.10，
超额按每 120 N 加扣 0.05，额外最多扣 0.10。后轮超过 0.5 N 加扣 0.04，超过 60 N 再扣 0.06。
几何安全点仍有可能在摆动、轮缘或机身处发生碰撞，必须核对实测。</p>
<p><b>为什么不能停步刷分。</b>前进按世界 X 位移每米加 5，每控制步扣 0.005。到达加 4，轻碰达标再加 2。
跌倒扣 4，越界扣 3，超时扣 2。每次新增玩具碰撞扣 0.25，事件严重度增量乘 0.20 扣分，
玩具接触时长每秒扣 0.5。以上与冲击、落地项一同构成探索环境的回报。
判断是否靠走慢换取低冲击时，仍需同时看实测前速和每米碰撞。</p></details>
<details><summary>复现 {exp.name} · GPU {exp.gpu} · 保持物理与视觉随机域</summary>
<p>使用 Isaac Lab 3.1、原机器人资源、冻结教师及 {exp.family} 组完整 1,800 轮存档和评估。
在仓库根目录设置 OLD 为原 E、I 实验的父目录，OUT 为本套独立新目录。下行只启动这一张卡，已启动整套时勿重复执行。</p>
<pre>bash tools/fade_six.sh "$OLD" "$OUT" 2400 {exp.gpu}</pre>
<p>1024 环境 × 128 步，微批 32 个环境，种子 31517。保留优化器和累计 50,000 轮排程。
第 1,800 轮先复测原模型，1,801–2,400 轮才运行本实验。每 25 轮换图，12 图一周期，含 4、8、12、16、24、32、48、64、80 玩具，
另加 48、64、80 各一次。600 轮恰好覆盖两种随机域配比。</p>
<p><b>物理与视觉。</b>全物理和强视觉环境占比在 75% / 70% 与 100% / 100% 两个周期之间交替。保留摩擦 0.1–4.5、载荷变化 −0.5 到 +3 kg、
质心各轴 ±5 cm、电机倍率 0.8–1.2、推力扰动、最长 20 ms 执行延迟及 IMU 与编码器独立延迟。
V25 相机保留 40–120 ms 基础延迟、抖动、低反射、缺失、冻结和安装偏差。强视觉中另有 25% 叠加深度偏置、
距离噪声及相关空洞。保留 UWB 包延迟。检查日志中的实际比例与时延。</p>
<p><b>纯学生评估。</b>16、24、48、80 玩具各测 10 张图，种子 990101–990110，每图 128 环境首局，共 1,280 局/档，
全物理与强视觉开启。仅允许学生发出指令，逐步核验执行延迟前动作。教师、高程图和仿真真值不能进入学生控制。
仿真结果不足以证明硬件可用，还需校准录制传感器流、时钟、控制延迟与保护逻辑。</p></details>
<details><summary>判定与记录 · 如何避免把退步误判为进步</summary>
<p>轻碰达标指到达、玩具碰撞不超过 2 次、全程玩具接触峰力不超过 60 N。平均峰力是逐局峰值再求均值。
建议按布局报告差值，核对每净前进米碰撞、跌倒和速度。重复使用的十张图属于验证集，选定后另测未参与调参的布局。</p>
<p>若有配对对照，按同轮分支差评价改动。程序的退步筛查另与本组迁移前学生比较。
任一档跌倒增加超过 2 个百分点、到达或轻碰下降超过 5 个百分点、前速损失超过 0.05 m/s，均为退步。
每局碰撞或峰力增幅超过 10% 且绝对增幅分别超过 0.1 次或 5 N 也记退步，零基线仅看绝对增量。</p>
<p>第 2,400 轮只做方向复核。若继续，先看 3,000 轮。第 6,000 轮起，24、48、80 玩具中至少两档需同时满足
碰撞减少至少 10%、峰力下降至少 5%、后轮重碰率不升和至少 6/10 图碰撞与峰力双降。
固定预算模式会记录性能失败，仍可训练至所请求站点，跑完不等于达标。</p>
<p>结果在 <code>$OUT/{exp.name}/index.html</code> 与本组 <code>timeline-2400.json</code>。
用 <code>eval-2400-80/evaluation.json</code> 复核布局明细。技术方案页不自动读取训练结果。</p></details>'''


def chapter(exp, *, book):
    end = '<footer><a href="#index">返回实验目录 ↑</a></footer>' if book else ""
    return f'''<article id="gpu{exp.gpu}">
<div class="tag"><b>GPU {exp.gpu} · {exp.name}</b><span>参照组　{exp.compare}</span></div>
<h2>{exp.question}</h2>
<p class="note"><b>已有证据　</b>{exp.history}</p>
{pair("要验证的判断", exp.hypothesis, "这张卡怎样训练", exp.treatment)}
{network(exp)}
{objective(exp)}
{pair("怎样读结果", exp.verify, "什么会推翻判断", exp.reject)}
<div class="proof"><b>代价与限制　</b>{exp.tradeoff}</div>
{controls(exp)}
<p class="note" style="margin-top:14px"><b>结论待定。</b>本实验尚无第 2,400 轮实测。以同一批布局的纯学生评估更新结论。</p>{end}</article>'''


def page(experiments):
    book = len(experiments) > 1
    if book:
        title = "学生能否选对点，也踩准点？"
        sub = ("六个实验逐项说明。先看 5 号原配置，再分别比较 4 与 3、7 与 6。五个 I 实验从同一份第 1,800 轮权重出发。"
               "1 号从 E 自己的存档续训，独立解释。")
        cards = "".join(
            f'<a href="#gpu{x.gpu}"><small>GPU {x.gpu}</small><b>{x.name}</b><span>{x.question}</span></a>'
            for x in experiments
        )
        contents = f'''<nav id="index" aria-label="按实验阅读">{cards}</nav>
<details><summary>启动整套六卡 · 第 2,400 轮停下复核</summary>
<p>在训练仓库根目录激活原 Isaac Lab 环境，OLD 指向原 E、I 所在父目录，OUT 使用新的独立输出目录。
确认资源与存档齐备后执行。每卡实验的单独启动方法见各章。</p>
<pre>bash tools/fade_six.sh "$OLD" "$OUT" 2400</pre>
<p>读取 <code>$OUT/index.html</code> 查看实际进度。用 <code>comparisons.csv</code> 对齐同轮结果。</p></details>'''
    else:
        title = experiments[0].name
        sub = f'GPU {experiments[0].gpu} 独立实验　·　{experiments[0].compare} 为参照'
        contents = ""
    chapters = "".join(chapter(x, book=book) for x in experiments)
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Toy · {escape(title)}</title><style>{STYLE}</style></head>
<body><header><small>TOY　/　精准落足　·　仿真技术报告　·　1,800 → 2,400 轮</small>
<h1>{escape(title)}</h1><p>{sub}</p><p>方案待验证。文中已有数字来自前序实验或明示算例。</p></header>
{contents}<main>{chapters}</main></body></html>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--out", type=Path, default=root / "Toy_Fade_Technical_Report.html")
    parser.add_argument("--standalone-dir", type=Path, help="directory for six independent reports")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page(EXPERIMENTS), encoding="utf-8")
    if args.standalone_dir:
        args.standalone_dir.mkdir(parents=True, exist_ok=True)
        for exp in EXPERIMENTS:
            dest = args.standalone_dir / f"{exp.name}.html"
            dest.write_text(page([exp]), encoding="utf-8")


if __name__ == "__main__":
    main()
