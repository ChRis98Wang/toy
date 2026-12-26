"""Standalone SVG diagrams for the six Toy experiments. No JS or assets required."""

from html import escape

NAVY = "#174574"
TEAL = "#006c60"
GOLD = "#a34d12"
VIOLET = "#6048a5"
GRAY = "#627589"
INK = "#122e45"
FILLS = {NAVY: "#f0f6ff", TEAL: "#e8f7f1", GOLD: "#fff3e4", VIOLET: "#f3f0ff", GRAY: "#f4f6f9"}


class Diagram:
    def __init__(self, exp, code, name, height):
        self.uid = f"g{exp.gpu}-{code}"
        self.title = f"GPU {exp.gpu} · {exp.name} · {name}"
        self.elements = [
            f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="{self.uid}-title" '
            f'font-family="Noto Sans CJK SC, PingFang SC, Microsoft YaHei, sans-serif" '
            f'viewBox="0 0 1160 {height}"><title id="{self.uid}-title">{self.title}</title><defs>'
        ]
        for c in FILLS:
            self.add(f'<marker id="{self.uid}-{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" '
                     f'markerWidth="7" markerHeight="7" orient="auto"><path fill="{c}" d="M0 0L10 5 0 10Z"/></marker>')
        self.add('</defs><rect width="100%" height="100%" fill="white"/>')

    def add(self, s):
        self.elements.append(s)

    def rect(self, x, y, w, h, fill, stroke="none", r=8, extra=""):
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" '
                 f'stroke="{stroke}" {extra}/>')

    def label(self, x, y, text, size=17, color=INK, bold=False, align="start"):
        self.add(f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{color}" '
                 f'font-size="{size}" font-weight="{700 if bold else 450}">{escape(text)}</text>')

    def node(self, x, y, w, h, title, *lines, c=NAVY):
        self.rect(x, y, w, h, FILLS[c], c, 10, 'stroke-opacity=".45" stroke-width="1.3"')
        self.rect(x, y + 13, 4, h - 26, c, r=2)
        top = y + (h - 25 * len(lines)) / 2 + 6
        self.label(x + 16, top, title, 19, c, True)
        for i, t in enumerate(lines, 1):
            self.label(x + 16, top + i * 25, t, 16)

    def wire(self, path, color=NAVY, *, stop=False, arrow=True):
        dash = 'stroke-dasharray="6 5"' if stop else ""
        tip = f'marker-end="url(#{self.uid}-{color[1:]})"' if arrow else ""
        self.add(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.1" '
                 f'stroke-linejoin="round" {dash} {tip}/>')

    def dot(self, x, y, c=NAVY, radius=4):
        self.add(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{c}"/>')

    def section(self, x, text, y=27, c=GRAY):
        self.label(x, y, text, 15, c, True)

    def figure(self, number, title, caption):
        return (f'<figure class="panel" id="{self.uid}"><div class="fighead"><h3>'
                f'<span>{number}</span> {title}</h3><button class="zoom" type="button" '
                f'aria-label="放大{self.title}">放大 ↗</button></div><div class="canvas">'
                + "".join(self.elements) + '</svg></div>'
                f'<figcaption>{caption}</figcaption></figure>')


def actor(e):
    """Show direct contributors to the pre-risk action and the final actuator target."""
    d = Diagram(e, "actor", "学生前向网络", 640)
    twin = e.family == "E"
    d.section(18, "01   机载输入与状态")
    d.section(300, "02   学习到的特征与候选点")
    d.section(630, "03   进入关节提案的分支")
    d.section(949, "04   50 Hz 控制")
    d.node(18, 45, 237, 112, "本体与相对航点", "IMU、关节、动作、相位", "本体 44 维 + 航点指令 5 维", "合记为 x₄₉")
    d.node(18, 199, 237, 103, "ToF 深度与帧龄", "10 Hz · 288 × 190", "降采样至 42 × 72", c=TEAL)
    d.node(18, 351, 237, 108, "逐腿点记忆", "24 帧 × 每帧 16 个点", "按腿读取证据 e₁₂₈", c=TEAL)
    d.node(18, 502, 237, 111, "历史风险图" if not e.anchored else "锚定风险图",
           "42 × 42 缓存 · 整格平移" if e.anchored else "32 × 24 逐步重采样",
           "卷积读图 · 32 × 24 概率", c=TEAL)
    d.node(300, 45, 277, 112, "FMN 行为主干", "深度 CNN + x₄₉", "Transformer-XL · 40 + 160", "同步读出 m₆₄ 与当前特征")
    d.node(300, 199, 277, 103, "独立计划预测" if twin else "选点与动作共享隐层",
           "m₆₄ + 本体 → 108 → 64 → 8" if twin else "m₆₄ + x₄₉ + e₁₂₈ + 速度",
           "锁起摆到落地的 XY 位移" if twin else "242 → 128，按腿拆为 4 × 32", c=VIOLET if twin else TEAL)
    d.node(300, 351, 277, 108, "候选落点 · 每腿 49 选 1",
           "242 → 128 → 392" if twin else "128 → 392，偏好与足迹风险",
           "可见性筛选 + 轮迹扫掠扣分", "仅在起摆时锁定 S", c=TEAL)
    d.node(300, 502, 277, 111, "场特征与时序输入", "每腿读取概率与两个方向差分",
           "再读 m₆₄、x₄₉、e₁₂₈ 和提案", c=VIOLET)
    d.node(630, 45, 252, 91, "基础动作 μ₀", "329 → 512 → 256 → 128", "输出 12 维归一化均值")
    if twin:
        d.node(630, 164, 252, 80, "计划修正 Δp", "位移锁 × 映射 · ±0.08 rad", c=VIOLET)
    else:
        d.node(630, 265, 252, 76, "每腿 48 维条件", "隐层 32 + 关节 9 + 相位 2", "再拼入锁点 5 维", c=TEAL)
    d.node(630, 265 if twin else 164, 252, 76 if twin else 80,
           "记忆修正 Δm" if not e.single else "记忆直连关闭",
           "e₁₂₈ 与 x₄₉ → 96 → 12" if not e.single else "证据仍参与候选评分", c=GRAY if e.single else NAVY)
    d.node(630, 373, 252, 86, "方向修正 Δs" if twin else "锁点修正 Δs",
           "128 → 24 · 乘锁点偏移" if twin else "四腿共享 48 → 32 → 3",
           "上限 ±0.05 rad" if twin else "置信度 × 相位 · ±0.12 rad", c=TEAL)
    d.node(630, 502, 252, 111, "时序风险预测" if e.single else "时序风险修正 Δr",
           "40 / 80 / 120 / 200 ms", "仅预测 · 直连关闭" if e.single else "按腿门控 · ±0.05 rad",
           c=GRAY if e.single else VIOLET)
    d.wire("M255 94H300")
    d.wire("M255 230H277V128H300", TEAL)
    d.wire("M76 302V351", TEAL)
    d.wire("M18 248H7V556H18", TEAL)
    d.wire("M440 157V199", VIOLET if twin else TEAL)
    d.wire("M577 90H630")
    if twin:
        d.wire("M577 220H601V204H630", VIOLET)
        d.wire("M577 398H630", TEAL)
        d.wire("M255 400H300", TEAL)
        d.wire("M276 400V319H630")
        d.dot(276, 400, TEAL)
    else:
        d.wire("M255 400H282V260H300", TEAL)
        d.wire("M434 302V351", TEAL)
        d.wire("M577 220H600V280H630", TEAL)
        d.wire("M577 398H608V318H630", TEAL)
        d.wire("M759 341V373", TEAL)
        if not e.single:
            d.wire("M282 260V177H607V194H630")
            d.dot(282, 260, TEAL)
    d.wire("M205 502V483H430V459", TEAL)
    d.wire("M255 558H300", VIOLET)
    d.wire("M577 555H630", VIOLET)
    # Distinct inputs to the normalized proposal. No direct bypass in Single-Lock.
    d.wire("M882 90H920V276H949")
    if twin:
        d.wire("M882 202H906V293H949", VIOLET)
    if not e.single:
        d.wire("M882 303H949" if twin else "M882 202H906V303H949")
    d.wire("M882 413H919V331H949", TEAL)
    d.node(949, 45, 193, 148, "动作路径", "基础 + 锁点" if e.single else "基础 + 计划 + 记忆" if twin else "基础 + 记忆",
           "共 2 路" if e.single else "+ 锁点 + 时序",
           "2 路修正已关闭" if e.single else "共 5 路" if twin else "共 4 路",
           c=TEAL if e.single else VIOLET)
    d.node(949, 260, 193, 86, "相加得提案 μ", "先折算到同一尺度", "12 维")
    d.wire("M1045 346V400")
    d.wire("M978 346V373H932V477H510V502", VIOLET, stop=True)
    d.label(531, 495, "读取提案，截断该输入梯度", 14, VIOLET)
    if not e.single:
        d.wire("M882 550H910V447H949", VIOLET)
    d.node(949, 400, 193, 94, "μ 直接解码" if e.single else "μ + 时序修正", "还原关节角并限位",
           "固定站姿作零点", c=NAVY)
    d.wire("M1045 494V533")
    d.rect(949, 533, 193, 80, INK)
    d.label(1045, 565, "12 个关节目标", 19, "white", True, "middle")
    d.label(1045, 592, "4 腿 × 3 关节", 16, "white", False, "middle")
    note = ("E 同时锁住计划位移和候选点。前者只随估计偏航旋转，后者随平移和偏航更新。"
            if twin else "点记忆参与选点，时序概率仍计算。两者都不再直接改关节。" if e.single
            else "记忆修正和锁点修正先叠加，时序头读到这个提案后，才给出最后一项修正。")
    return d.figure("A", f"{e.name} 的学生网络", note +
                    " 实线表示前向传值，虚线表示输入截断梯度。重复使用的张量在框内按名称标明。")


def memory(e):
    d = Diagram(e, "memory", "FMN 行为主干", 502)
    d.section(18, "输入与编码")
    d.section(325, "10 Hz 新帧写入")
    d.section(655, "50 Hz 同步读取")
    d.section(931, "每 20 ms 出动作")
    d.node(18, 46, 253, 85, "深度 CNN", "1 → 16 → 32 → 32", "展平 6,336 → 64")
    d.node(18, 177, 253, 89, "当前本体与指令", "44 维本体 + 5 维航点", "曝光年龄另送同步查询")
    d.node(18, 323, 253, 133, "GRU 里程计", "只读 44 维本体 · 宽 256",
           "镜像融合后估计 Δx、Δy、Δψ", "用于标签对齐与移动锁点", c=TEAL)
    d.node(325, 46, 269, 85, "融合观测 · 两个编码器", "64 + 44 + 5 = 113",
           "当前与记忆各自 113 → 256")
    d.node(325, 177, 269, 89, "Transformer-XL × 6", "8 头 · 宽 256 · FFN 1,024", "24 维相对位姿参与注意力", c=TEAL)
    d.wire("M271 88H325")
    d.wire("M271 206H297V113H325")
    d.wire("M149 266V323", TEAL)
    d.wire("M448 131V177", TEAL)
    d.label(458, 159, "新帧 token", 15, TEAL)
    d.rect(325, 304, 549, 170, FILLS[TEAL], TEAL, 11, 'stroke-opacity=".45"')
    d.label(342, 332, "Memory Bank　·　每层 200 个槽位", 19, TEAL, True)
    d.label(342, 361, "160 个长期槽 · 注意力筛选", 16)
    d.label(660, 361, "40 个近期槽 · FIFO", 16)
    # Each strip segment is a group of eight slots.
    for i in range(25):
        d.rect(342 + 18*i + (50 if i >= 20 else 0), 373, 15, 33,
               (TEAL if i < 20 else NAVY), r=3, extra=f'opacity="{.58 + (i % 5) * .09:.2f}"')
    d.wire("M749 389H703", TEAL)
    d.label(342, 436, "每竖条代表 8 槽。近期槽移出的条目竞争长期槽。", 16)
    d.label(342, 459, "两帧之间推进位姿标签，缓存不重复写入。", 16)
    d.wire("M397 266V304", TEAL)
    d.wire("M555 304V266", TEAL)
    d.wire("M271 390H325", TEAL, stop=True)
    d.node(655, 46, 203, 85, "当前分支", "当前特征 256 维", "复用最新视觉向量")
    d.node(655, 177, 203, 89, "SyncReader", "查询 50 → 32", "末层最近 8 槽", c=TEAL)
    d.wire("M594 88H655")
    d.wire("M594 218H655", TEAL)
    d.label(624, 209, "64", 14, TEAL, True, "middle")
    d.wire("M836 371V266", TEAL)
    d.node(931, 46, 211, 167, "基础动作头", "256 + 64 + 9 零位", "329 → 512 → 256", "→ 128 → 12", "ELU 多层感知器")
    d.wire("M858 88H931")
    d.wire("M858 219H896V172H931", TEAL)
    d.dot(896, 219, TEAL)
    d.wire("M896 219V407H931", TEAL)
    d.node(931, 256, 211, 79, "基础均值 μ₀", "与逐腿修正相加")
    d.wire("M1030 213V256")
    d.node(931, 366, 211, 90, "记忆特征 m₆₄", "供风险、候选、辅助头", "同步残差 + 保持读数", c=TEAL)
    return d.figure("B", "记忆如何写入，关节如何在两帧之间更新",
                    "图中层宽按默认 paper 配置。实际续训从存档恢复 profile。"
                    "里程计输出作为几何变换使用，基础头预留的 9 个里程计输入位置填零。")


def spatial(e):
    d = Diagram(e, "risk", "空间选点与时序风险", 544)
    d.section(18, "空间风险 · 一张局部图")
    d.section(304, "分类与偏好 · 每腿 49 个分数")
    d.section(613, "起摆时一次决策")
    d.section(925, "锁点如何改动作")
    d.node(18, 46, 239, 110, "锚定缓存 · 42 × 42" if e.anchored else "旧图缓存 · 32 × 24",
           "整格移动 · 临时读出" if e.anchored else "每步插值 · 覆盖历史",
           "凸起、支持、年龄、已知", "四通道 · 每格 4 cm", c=TEAL)
    d.node(18, 204, 239, 126, "Risk Field", "卷积通道 4 → 32 → 32",
           "→ 16 → 1 · 第二层空洞率 2", "m₆₄ 经 FiLM 调制第一层", "输出 32 × 24 风险概率", c=TEAL)
    d.wire("M137 156V204", TEAL)
    d.node(304, 46, 253, 110, "候选网络", "m₆₄ + x₄₉ + e₁₂₈ + 速度",
           "242 → 128 → 4 × 2 × 49", "分出偏好 b 与风险 logit r")
    d.node(304, 204, 253, 126, "足迹与扫掠 C", "前足查落点 · 后轮取 21 点",
           "轮心至目标的平面线段", "65% 最大值 + 35% 均值", "未知区域用 0.5 先验", c=TEAL)
    d.wire("M257 267H304", TEAL, stop=True)
    d.rect(613, 46, 265, 284, FILLS[TEAL], TEAL, 10, 'stroke-opacity=".45"')
    d.label(632, 76, "7 × 7 候选 · 单腿示意", 19, TEAL, True)
    for i in range(7):
        for j in range(7):
            color = ("#c1d1d6" if (i + j < 3 or i > 5 or i - j > 3 or j == 6) else
                     "#de8148" if (i, j) in [(1, 3), (2, 3), (2, 4), (3, 3), (4, 1)] else "#83c6b5")
            if (i, j) == (3, 4):
                color = TEAL
                d.rect(629 + 18*j, 92 + i*18, 21, 21, "none", TEAL, r=4, extra='stroke-width="2"')
            d.rect(632 + 18*j, 95 + i*18, 15, 15, color, r=3)
    for i, (color, t) in enumerate([("#c1d1d6", "无支持"), ("#de8148", "禁落"), ("#83c6b5", "可选"), (TEAL, "锁定 S")]):
        d.dot(777, 110 + 32*i, color, 6)
        d.label(791, 116 + 32*i, t, 16)
    d.label(631, 249, "有效格才参加比较", 17, TEAL, True)
    d.label(631, 277, "b + ln 支持度", 17)
    d.label(631, 304, "− 2 softplus(r) − 1.5 C", 17)
    d.wire("M557 105H613")
    d.wire("M557 274H613", TEAL, stop=True)
    d.node(925, 46, 217, 110, "锁点状态 S", "每腿 x、y、置信度", "起摆写入 · 里程计搬移", "无支持则锁点修正为零", c=TEAL)
    d.wire("M878 101H925", TEAL)
    if e.family == "E":
        d.node(925, 204, 217, 126, "方向映射", "隐层 128 → 4 × 3 × 2",
               "按腿乘锁点偏移向量", "相位与置信度参与门控", "另有独立摆腿计划", c=TEAL)
    else:
        d.node(925, 204, 217, 126, "条件解码", "隐层 32 + 本腿关节 9",
               "+ 时钟 2 + 锁点 5", "共享 48 → 32 → 3", "乘相位门与置信度", c=TEAL)
    d.wire("M1034 156V204", TEAL)
    d.node(18, 395, 239, 111, "四腿读场 · 12 维", "名义中心取 p、Δx、Δy", "概率与两个方向差分", "投影后加入预测隐层", c=VIOLET)
    d.wire("M137 330V395", VIOLET, stop=True)
    d.node(304, 395, 253, 111, "时序预测 · 120 ms", "m₆₄ + x₄₉ + e₁₂₈ + μ₁₂",
           "253 → 96 → 4 × 2", "接触与接触后重碰概率", c=VIOLET)
    d.wire("M257 447H304", VIOLET)
    d.node(613, 395, 265, 111, "嵌套时间窗", "96 → 24，分配长短窗概率",
           "40 / 80 / 120 / 200 ms", "4 个窗口 × 4 腿 × 2 事件", c=VIOLET)
    d.wire("M557 447H613", VIOLET)
    d.node(925, 395, 217, 111, "只输出概率" if e.single else "时序修正 Δr",
           "保留风险损失" if e.single else "253 → 64 → 24",
           "不写入关节目标" if e.single else "概率门控 + 多窗修正",
           "Δr = 0" if e.single else "叠加后限幅 ±0.05 rad", c=GRAY if e.single else VIOLET)
    d.wire("M878 447H925", VIOLET, stop=not e.single)
    d.section(303, "时序支路另读图 A 的关节提案 μ，预测执行后的接触风险", 374, VIOLET)
    return d.figure("C", "空间风险参与选点，时序风险预测接触",
                    "格子展示筛选规则，不代表实测。地图扣分 C 先量化到 8 位，使用时除以 255。"
                    "风险分类器和地图在评分处截断梯度。120 ms 重碰概率等于接触概率乘以接触后的条件重碰概率。")


def teacher(e):
    d = Diagram(e, "teacher", "冻结教师的标签生成网络", 387)
    d.section(18, "冻结教师  ·  Trot Precision  #22,408", c=GOLD)
    d.section(561, "仅训练端持有几何信息，学生不读取教师张量", c=GOLD)
    d.node(18, 49, 226, 100, "教师观测 · 56 维", "速度、姿态、关节历史", "相位与任务输入", c=GOLD)
    d.node(290, 49, 228, 100, "FPM · 扫描中心", "56 → 128 → 128 → 8",
           "四腿各预测 XY 偏移", c=GOLD)
    d.node(561, 49, 264, 100, "特权扫描 · 340 维", "四腿 9 × 9 高程共 324 维",
           "中心 8 维 + 目标偏移 8 维", c=GOLD)
    d.node(872, 49, 270, 100, "教师 Policy", "56 + 340 → 512 → 256",
           "→ 128 → 12 维 tanh 残差", c=GOLD)
    d.node(18, 211, 226, 100, "仿真与步态状态", "位置、姿态、局部几何", "相位、当前航点与旧计划", c=GOLD)
    d.node(290, 211, 228, 100, "世界系落点规划", "步态可达性与足迹净空",
           "起摆后锁定目标 T", c=GOLD)
    d.node(561, 211, 264, 100, "足端轨迹与 IK", "起点到落点 · 计算抬脚高度",
           "按相位衔接名义步态", c=GOLD)
    d.node(872, 211, 270, 100, "关节参考 qᵀ", "IK 基准 + 缩放后的残差", "按关节与执行器范围限位", c=GOLD)
    for y in (99, 261):
        for x, x2 in ((244, 290), (518, 561), (825, 872)):
            d.wire(f"M{x} {y}H{x2}", GOLD)
    d.wire("M1007 149V211", GOLD)
    d.wire("M404 211V180H691V149", GOLD)
    d.label(456, 174, "目标相对扫描中心的偏移", 15, GOLD)
    d.wire("M404 311V354H798", GOLD, stop=True)
    d.wire("M1007 311V354H976", GOLD, stop=True)
    d.label(887, 360, "仅作监督标签", 18, GOLD, True, "middle")
    return d.figure("D", "教师怎样生成关节参考与计划落点",
                    "FPM 决定去哪里读高度。规划器决定落到哪里。当前动作使用延迟观测，下一锁点依据仿真真值更新，"
                    "冲突计划会标记。教师训练用的世界模型与价值网络不参与这次打标。")


def training(e):
    d = Diagram(e, "train", "蒸馏与 PPO 训练图", 494)
    d.section(18, "同一批学生轨迹")
    d.section(301, "监督与仿真反馈")
    d.section(607, "本组损失与参数更新")
    d.section(925, "梯度到达位置")
    d.node(18, 46, 236, 103, "冻结教师 · 无梯度", "关节 qᵀ 与教师计划 T", "实控 0% · 只打标签", c=GOLD)
    d.node(301, 46, 259, 103, "动作与排序监督", "关节、增量、教师 FK 轨迹", "计划偏移与候选排序 CE", c=GOLD)
    d.node(607, 46, 271, 103, "α × 教师目标", "1,801 轮约 0.42" if e.fade else "所有站点 α = 1",
           "2,400 轮 0.26 · 6,000 轮 0" if e.fade else "全程保留模仿梯度", c=GOLD)
    d.node(925, 46, 217, 103, "学生策略", "动作头与偏好分支", "记忆与计划预测", c=NAVY)
    d.node(18, 194, 236, 104, "学生执行 · 100%", "约 40% 确定性取最大值", "约 60% 探索采样", "起摆点 S 与关节动作", c=NAVY)
    d.node(301, 194, 259, 104, "Isaac Lab 物理步", "测量首次触地 A、碰撞", "进度、终止与接触峰力", "几何真值仅用于训练", c=TEAL)
    d.node(607, 194, 271, 104, "落地对照 A − S" if e.fade else "落地对照 A − T",
           "安全自选点 · 危险另扣" if e.fade else "教师计划 · 学生点只记录",
           "延迟校正与指令 FK", "回报中的触地代价", c=TEAL)
    d.node(925, 194, 217, 104, "关节执行路径", "校正动作与轨迹", "不穿过仿真器反传", c=TEAL)
    d.node(18, 357, 236, 108, "训练专用 Critic", "49 维输入 + 84 个零", "133 → 256 → 128 → 1", "估计 V，单独拟合回报", c=VIOLET)
    d.node(301, 357, 259, 108, "探索样本 · GAE", "进度与触地回报 + V", "γ = 0.99 · λ = 0.95", "优势估计截断梯度", c=VIOLET)
    d.node(607, 357, 271, 108, "联合 PPO · clip 0.2", "起摆类别 log π + 关节 log π", "重放原锁点，不重新抽样",
           "候选无竞争时无选点梯度", c=VIOLET)
    d.node(925, 357, 217, 108, "偏好与连续动作", "仅探索环境更新 PPO", "不经过离散索引求导", c=VIOLET)
    for y, c in ((97, GOLD), (246, TEAL), (411, VIOLET)):
        d.wire(f"M254 {y}H301", c, stop=y != 246)
        d.wire(f"M560 {y}H607", c, stop=y == 246)
        d.wire(f"M878 {y}H925", c)
    d.wire("M130 194V149", GOLD, stop=True)
    d.label(142, 177, "同状态打标", 15, GOLD)
    d.wire("M431 194V149", GOLD, stop=True)
    d.wire("M431 298V357", VIOLET, stop=True)
    d.wire("M737 298V328H499V357", VIOLET, stop=True)
    d.label(518, 350, "实际触地结算", 15, VIOLET)
    d.label(742, 175, "S 由学生在起摆时锁定" if e.fade else "T 为教师锁定目标", 15, TEAL if e.fade else GOLD, True, "middle")
    return d.figure("E", "哪些损失改变选点，哪些损失改变动作",
                    "橙色为教师监督，绿色为触地反馈，紫色为探索样本的 PPO。右列列出受到更新的模块。"
                    "仿真器只返回采样结果。确定性学生也参加监督训练。")
