# QYRO T1 玩具避障 · Isaac Lab 3.1 无教师 TGI

[两机配置与验收](ISAACLAB_31.md) · 本机 `--lab-task cat-progressive`，194 `--lab-task trot-risk`。均默认开启物理和 Actor CUDA Graph。两个预设由 tools.strict_timed 读取，不需要额外指定后端。

## 父分支 mjlab · 无教师 Trot Risk

以下安装与运行方式仅供原 mjlab 环境使用。

CUDA 计时训练默认使用 2048 个环境、1024 个 WM 起点和 4096 条想象轨迹。参见[4090 性能设置与诊断](DEPLOY_DR.md#4090-上的计时训练)。

`experiment/tgi-no-teacher-risk` 在无教师 Trot 上加入训练期的首碰风险估计。**最终策略只需 FPM、Actor 和观测处理。** 它根据本体、五维 waypoint 和高度图直接给出 12 个关节目标。几何落点用于训练奖励、Critic 和评测，策略不接收安全点偏移，也不调用规划器、IK 或名义步态生成器。此版本没有 Teacher 动作模仿损失。

在独立目录中从头训练或迁移兼容的 Trot 无教师策略。本分支的存档采用 `direct_joint_v1` 动作和 `trot` 步态。小跑与猫步各自训练、恢复、评估和导出。旧版 IK 残差权重留在原版本使用。模型效果与真机适用性尚未验证。

1. 按[本地资产说明](assets/README.md)准备受许可的 `assets/t1.xml`，按[安装指南](START_HERE.md)检查环境。
2. 按下文使用首碰终止课程和 `--toy-risk expected`。训练与评测都固定 [`deploy` 随机域](DEPLOY_DR.md) 和 `fan` 航点，便于做同场对照。
3. 评估从起点出发的无碰撞到达率、碰撞次数和峰值力，再[导出策略](#导出策略)。

仿真使用 mjlab 和 MuJoCo Warp，学习器从 [ETH TGI 的 ANYmal 四足版本](https://github.com/leggedrobotics/terrain-grounded-imagination/tree/ac75a3233f4fcdffb9d677be9d7284fb801a7619/tgi_anymal) 移植。只做仿真，GPU 任务由操作者手动启动。

## 无教师 Trot + Risk

在已安装 GPU 环境和本地模型的独立工作目录中，由操作者手动从零训练。示例使用物理卡 1，进程内可见设备为 `cuda:0`。

```bash
CUDA_VISIBLE_DEVICES=1 IMAGINATION_MICROBATCH=4096 .venv/bin/python -m tools.strict_timed \
  --device cuda:0 --num-envs 2048 --rollout 40 --seconds 86400 --budget 86400 \
  --reward-profile trot-clearance --limit-n 0.5 --toy-risk expected \
  --waypoint-mode fan --dr-profile deploy --out "runs/trot-risk-$(date +%Y%m%d-%H%M%S)"
```

从 16 件玩具开始，任一物理子步的玩具接触力超过 0.5 N 即终止。2048 个环境下，每个布局统计 4096 个从起点出发的回合。连续两次到达率至少 65% 升级，连续两次低于 25% 降级。预热回合不计入升降级。

- `--toy-risk off` 是默认值，复用无教师 Trot 的严格课程。保持其他参数相同可对照 Risk 的效果。
- `--toy-risk shadow` 用每个新仿真步的首碰标签训练风险模型。输入是前脚、前小腿和其余身体三组的最小扫掠间隙。三组共同预测一次超限概率。缓存里的旧样本不重复计数。
- `--toy-risk expected` 同时将该概率用于想象回报。按碰撞和未碰撞两种结果加权当步奖励，并按存活概率折扣后续回报。Actor 更新时冻结风险模型参数，动作梯度仍能通过扫掠间隙和轮端 WM 回传。真实回报使用仿真结果。推理时只需原有策略。

检查日志中的 `toy_risk`、`risk_positives`、`risk_negatives`、`risk_brier` 和 `imagined_hazard`。正负样本数的较小值从 16 增到 64 时，`risk_mix` 从 0 线性增到 1。这个系数只反映样本数量，校准效果还需在新布局上评估。恢复训练时保留相同的风险模式和碰撞阈值。

## 两组无教师实验

| 训练分支 | 摆腿顺序（起始相位 0） | 每腿周期频率 | 支撑占比 | 平地抬脚奖励目标 |
| --- | --- | --- | --- | --- |
| `experiment/cat-wheel-wm` | 左后 → 左前 → 右后 → 右前 | 0.86 Hz | 79.3% | 85 mm |
| 本分支 `experiment/tgi-no-teacher-risk` | 左前与右后 → 右前与左后 | 1.65 Hz | 60% | 79 mm |

时钟决定各腿期望的支撑、摆动和落地时间。Actor 通过相位观测与奖励学习关节控制。训练无需外部动作文件，也不会给关节叠加时钟轨迹。

## TGI 预热

默认先用仿真数据更新 WM 与 FPM。前 300 轮冻结 Actor 和 Critic，第 301 轮开始策略训练，第 1501 轮改用 FPM 预测的扫描中心。详见[阶段、缓存和续训](CONTACT_COURSE.md#wm-与-fpm-预热)。

## 可选的继续行走课程

[继续行走课程](CONTACT_COURSE.md) 通过 `--continue-on-contact` 启用独立的步态约束和碰撞代价，只支持 `--toy-risk off`。`tools/contact_course.sh` 进入这一课程。首碰风险实验使用上方的严格训练命令。

## 五维终点指令与动作

新策略每 20 ms 读取一次航点指令 `[x^h, y^h, sin(ψ_goal − yaw), cos(ψ_goal − yaw), T_remaining]`。`straight` 的目标固定在 `(3.12 m, 0 m, 0 rad)`。`fan` 依次采样世界坐标下的前方子目标，到达或越过当前子目标后更新，最后一段指向终点线。前两项是从机身指向当前航点的水平向量，转到当前航向坐标系后按向量长度限幅至 5 m。最后一项是本回合还剩多少秒，默认时限 18 s。想象轨迹从采样时刻继承倒计时，每步扣除 0.02 s。步态和速度奖励仍使用 0.20 m/s 的前进目标。

交互回放 `./play.sh` 沿用存档的航点模式。新版 `fan` 存档每局随机换路线，玩具布局和物理随机域种子独立于航点。无航点记录的兼容旧存档默认直行，可用以下命令切换到扇形场地。

```bash
./play.sh --checkpoint runs/latest.pt --training-scene --waypoint-mode fan --camera top --paused
```

绿色门是终点线，金色 `WP` 标记当前航点和目标朝向。左上角显示航点坐标、距离和路线种子。按 `N` 从起点换一条随机路线，按 `R` 用当前路线种子重播。指定 `--waypoint-seed 105` 可固定航点随机序列，`--waypoint-seed layout` 与布局种子配对，`--waypoint-seed random` 每回合重抽。指定航点种子会启用 `fan`。即使使用同一个种子，后续目标仍会随实际位姿改变。固定终点可用 `--waypoint-mode straight`。

`./play.sh --headless` 的扇形航点默认与布局种子配对。对照时固定场地模式、玩具数、布局种子、相位、步数和随机域。继续行走的存档默认记录碰撞并继续，严格存档和显式 `--limit-n 0.5` 会在接触超过阈值时终止。

Actor 输出 12 维归一化动作。训练采样可在限幅前加探索噪声。无噪声时，`Task.targets` 和导出模型使用以下换算。

```text
action   = clamp(tanh(logits), action_low, action_high)
q_target = q_home + scale × action
```

`q_home` 来自本地模型固定的 `home` 姿态。关节按左前、右前、左后、右后排列，每条腿依次是髋外展、髋屈伸、膝。每腿的 `scale = [0.40, 0.90, 1.20]` rad。动作上下限为关节和执行器限位折算后的共同范围，再约束到 ±1。后轮被动。相位的正弦与余弦仍进入观测，时钟用于训练奖励，动作换算与相位无关。

## 网络与每轮训练

| 网络 | 默认维度 | 用途 |
| --- | --- | --- |
| FPM | 56 → 128 → 128 → 8 | 预测各足下次触地位移，确定高程扫描中心 |
| Actor | 388 → 512 → 256 → 128 → 12 | 输出四条腿的归一化动作 |
| Critic | 453 → 512 → 256 → 1 | 只在训练中估计状态价值 |
| Impulse WM | 312 → 1024 → 1024 → 1024 → 932 | 只在训练与诊断中预测状态变化和接触力 |

以下为 FPM 接管后的训练过程。

1. `tools/contact_course.sh` 默认 2048 个环境各采样 40 步，共 81,920 条转移。每个 20 ms 控制周期包含 5 个 4 ms 物理子步。
2. 用仿真的下一状态、接触力和承重标签更新 WM，批量最多 1024，窗口最多 8 步。随后用同一回合内观测到的下一次落地位置更新 FPM。
3. 从本批采样中抽取 4,096 个起点，继承相位、上一动作、倒计时和奖励用落足目标。冻结 WM、FPM、Critic 参数，循环执行 Actor、WM 和奖励计算，展开 32 步（0.64 s）。用 Critic 估计后续价值，按事件截断回传，通过 BPTT 更新 Actor。
4. 用仿真和想象的 λ 回报更新 Critic。折扣为 0.99，λ 为 0.95。回到采样步骤。

## 轮端动力学与验证

- [接触几何](t1/wheel_geometry.py)按半径 70 mm、半宽 15 mm 的有限圆柱查询地面和刚性玩具。每轮保留平地支撑及玩具底、顶、前、后五路。地面支撑与前方立面可同时生效。分类依据为指向轮子的法向，竖直分量占优时按正负分底、顶，其余按水平法向与机身朝向的点积分前、后。立面向上摩擦不计作支撑。两个前足各保留单点合力。
- [采集器](t1/wheel_labels.py)先按来源和方向分组，再对五个物理子步取均值。轮轴约束力矩取自求解器，关节阻尼另算。超限标签保留任何一个子步单点超过 0.5 N 的事件。WM 每个接触点读取间隙、法向和材料点速度，另加每轮沿滚动方向 9×3 个高程点。Actor 的每足 9×9 输入不变。
- [动力学求解](t1/wheel_dynamics.py)根据间隙和法向速度估计压缩量，网络学习载荷概率、正的法向力增益和两个方向的切向增益。各接触处切向力反向阻碍滑移，模长限制为 μFₙ。每轮用一个角速度同时满足所有接触点的力矩平衡。轮轴惯量和标称滑动摩擦系数从编译的 MJCF 读取。用恒定平均力矩近似 5 个阻尼子步，默认被动阻尼 0.5 N·m·s/rad，未施加主动轮力矩。
- [状态更新](t1/eth/networks.py)保留 21 个力臂做 JᵀF，再由学习到的映射计算机身和腿的变化。滚动角和轮速直接由轮轴方程更新。反传使用隐式求导，几何分区和最近面选择固定。新的玩具撞击分区能在轮底持续支撑时触发事件截断。同一分区持续命中只在首次命中时触发。
- [监督](t1/learner.py)保留 8 步自回归窗口，并单独拟合首步真实撞击力。样本充足时优先分配最多四分之一的 WM 起点给轮端碰撞，剩余起点均匀随机选取。归一化使用均匀样本。Actor 不接收这些标签。
- 模型只在每个玩具分区保留最近接触，同一凸形玩具对应一个分区。斜向棱边使用有限分离轴近似。轮轴局部求解固定上游腿的瞬时运动，按平均力矩积分。默认地形是平地和固定玩具，台阶边缘作为测试场景。训练中的域随机化若改变了质量或摩擦，轮端解析部分仍使用标称参数。

在已准备好本地训练 XML 的工作树运行下面的短测。第一条在 2107 布局生成 64 条 8 步轨迹，重复拟合 WM 80 次，在 2110 布局复测。第二条只评估指定权重。两条都不会写入训练目录。

```bash
.venv/bin/python -m tools.wheel_probe --hidden 1024 --updates 80 --test-seed 2110
.venv/bin/python -m tools.wheel_probe --checkpoint /path/to/latest.pt --test-seed 2110
```

比较轮速与轴力矩的平均绝对误差、发生侧撞时的三维力误差和预测零力的基线。8 步开环误差只统计中途未复位的轨迹。短测在箱体附近主动设置不同轮速、初始间隙和少量压入，单步统计含复位后的样本。检查策略通关率还需运行[独立评估](CONTACT_COURSE.md#单个策略的评估与导出)。回放时 `--diagnostics N` 输出每轮五路预测力、实测力、间隙、接触点和轮轴力矩。

## 导出策略

用本分支训练出的完整存档导出独立 TorchScript 文件。导出时需有训练用的 `assets/t1.xml`，加载独立文件时无需该模型或训练仓库。把 `RUN` 换成本次训练目录，输出文件须为新路径。

```bash
RUN=runs/check-cpu
.venv/bin/python -m tools.export_policy --checkpoint "$RUN/latest.pt" --output "$RUN/policy.ts"
```

下例展示调用方式。先按下表准备输入，所有张量均为同设备的 `float32`。

```python
import torch

policy = torch.jit.load("runs/check-cpu/policy.ts", map_location="cpu").eval()
with torch.inference_mode():
    action, q_target = policy(proprio, feet_xy, base_xyz, rotation, heights, origin_xy, resolution)
```

| 参数 | 形状 | 含义 |
| --- | --- | --- |
| `proprio` | `[N,56]` | 按下方[观测表](#策略实际输入)构造，含相位与五维 waypoint，模型内置归一化 |
| `feet_xy` | `[N,4,2]` | 世界系当前足端 XY，米，按左前、右前、左后、右后排列 |
| `base_xyz` | `[N,3]` | 世界系机身位置，米 |
| `rotation` | `[N,3,3]` | 从机身系到世界系的旋转矩阵 |
| `heights` | `[Nx,Ny]` | 同批共用的世界系高度图，至少 2×2，米，第一维为 X |
| `origin_xy` | `[2]` | 高度图原点在世界系的 XY，米 |
| `resolution` | `float` | 正的网格间距，米 |

返回 `action[N,12]` 和 `q_target[N,12]`。前者已经限幅，写入下个周期的上一动作。后者直接作为关节目标角，单位 rad。调用方仍需提供实测或估计的状态、指令和对齐的高度图。导出不包含传感器处理、状态估计或真机控制接口。

## 本机交互仿真

```bash
bash install.sh cpu
./play.sh --checkpoint runs/check-cpu/latest.pt --paused --body FL-foot
```

未指定权重时，优先使用 `runs/strict-current/latest.pt`，再依次检查 `runs/current/latest.pt` 和 `runs/latest.pt`。可用 `--checkpoint` 明确选择。严格存档自动启用玩具接触力终止。请确认所选权重为本分支的 `direct_joint_v1` 存档。窗口左上角显示实际加载的迭代号。启动时固定模型，想换到更新的权重请重开窗口。默认强制使用布局 7 和 112 个固定玩具，所以训练处于平地阶段也可以检查密集场地。

```bash
PT=runs/check-cpu/latest.pt
./play.sh --checkpoint "$PT" --training-scene
./play.sh --checkpoint "$PT" --body RL-wheel --solo --speed 0.5
./play.sh --checkpoint "$PT" --camera top --seed 101 --toys 64
./play.sh --checkpoint "$PT" --headless --steps 50 --commands 5 --diagnostics 5
./play.sh --reference --seed 7  # 单独观察名义步态对照
./tools/local.sh test
```

`./tools/local.sh play --viewer` 也会进入新窗口。旧的无界面 `./tools/local.sh play` 和 `compare` 仍默认读取 `runs/latest.pt`，可传 `--checkpoint`。脚本使用 CPU 物理仿真，Warp 初始化时可能提示找不到 CUDA 设备。窗口只负责显示，诊断图形不参与物理碰撞或策略计算。

| 快捷键 | 操作 |
| --- | --- |
| 空格、→、R、N | 暂停或继续、单步 20 ms、重播当前路线、换一条随机扇形路线。默认循环，`--once` 只运行一次 |
| V | 跟随、俯视、全景之间切换 |
| 1、2 | 开关粉色 FPM 落足预测点、四足扫描点。深蓝代表低平地面，黄色代表凸起 |
| 3、4 | 开关浅绿色接触模型、世界坐标系下的接触力箭头 |
| [ 和 ] | 轮换 13 组接触部位，面板显示当前选中部位的间隙、预测载荷概率、三轴力和最近 2 秒竖直力曲线 |
| 5 | 只看当前接触组及对应腿的扫描点。选机身时保留四足扫描 |
| O、P、I | 切换本体及指令观测页和力学页、隐藏右侧面板、隐藏全部文字和面板 |
| W | 开关终点线、当前航点、方位箭头与剩余距离。可用 `--no-waypoint` 隐藏标记，指令输入不受影响 |
| M | 显示白色安全参考点与最近一次实际落地。绿色为精准落地，红色为碰玩具，橙色为其他偏差 |

### 如何读图

- 左侧显示 12 个关节的实际目标角，单位为弧度。S 为时钟要求支撑，C 为实际竖直力超过 2 N。每腿依次为髋外展、髋屈伸、膝。两后轮没有指令，只有被动阻尼。
- FPM 预测下一次落足相对当前足端的水平位移。世界坐标中的点先经过机身偏航角旋转，Z 值查自高度图。每个预测点周围沿偏航方向取 9×9 个点，覆盖 20×20 cm，间距 2.5 cm。右侧小图朝上为前，左侧为机器人左方。M 键显示的白色点是落地奖励使用的目标，粉色点是 FPM 预测。
- 四个末端、四条小腿、四条大腿与机身组成 13 个接触组。绿色轮廓表示世界模型使用的代理几何。青色箭头为模型用上一步状态和当前动作预测的接触力，后轮分别绘制各接触点。橙色为 mjlab 求解器同一控制周期的 5 个物理子步平均合力。实际力箭头锚点按子步接触力模长加权。为区分重叠箭头，绘制时左右偏移 9 mm。箭头默认每牛顿 2 mm，最大 45 cm，低于 0.5 N 隐藏，面板保留实际数值。
- 右侧 Error 为选中部位的三维力差的模长，Mean/13 为全部 13 组的平均误差。Next-state error 依次为机身位置、线速度、角速度的单步向量误差。初始暂停时尚无仿真测量，按 → 后才开始对比。力曲线覆盖最近 100 个控制周期。
- `--diagnostics N` 每隔 N 步打印一次原始数值。包含实际送入策略的观测与扫描、FPM 世界坐标、各组预测力与仿真力、接触位置、预测载荷概率和机身误差。`--commands N` 按相同间隔输出各关节的目标值。

### 策略实际输入

下表是策略归一化前的 56 维观测顺序，索引从 0 开始。

| 索引 | 维数 | 物理量或计算 |
| --- | ---: | --- |
| 0–2 | 3 | 机身坐标系线速度 |
| 3–5 | 3 | 机身坐标系角速度乘 0.2 |
| 6–8 | 3 | 重力单位向量投影到机身坐标系 |
| 9–22 | 14 | 所有关节相对 home 的 sin(q − q_home)，含后轮 |
| 23–36 | 14 | 关节速度乘 0.05，含后轮 |
| 37–48 | 12 | 上一控制周期的归一化动作，复位时为 0 |
| 49–50 | 2 | 全局相位 sin(2πφ)、cos(2πφ)，小跑每 20 ms 增加 0.033 周期，达到 1 后取余 |
| 51–52 | 2 | 当前航点在机身航向坐标系中的相对 XY，向量长度最多 5 m |
| 53–54 | 2 | 目标偏航角减当前偏航角的正弦和余弦 |
| 55 | 1 | 本回合剩余秒数 |

FPM 读取以上 56 维，输出四足各自的二维落点预测。Actor 输入共 388 维，依次为上述 56 维、324 个相对高度和 8 维航向系下相对机身的预测落点 XY。相对高度为机身高度减地形高度再减 0.4 m，裁剪到 ±1。Critic 共 453 维，按本体与指令 56、大范围高度 50、接触标志 4、局部高度 324、预测落点 8、安全目标相对预测点的偏移 8、前足与前小腿及其他部位最小净空 3 拼接。无合法目标时对应腿的偏移置零。

世界模型输入 312 维，包括 40 维机体和关节状态、122 维原地形特征、124 维新增轮端特征、当前与上一步各 12 维归一化动作、2 维时钟。仿真提供已知地形和状态，实测接触力用于监督与评测。

## 训练输出

运行产物保存在本地 `runs/`，不随源码发放。每次使用独立输出目录。匹配任务和版本后才恢复权重。详细续训约束见 [Agent 交接](AGENTS.md)。

## 修改后上传和训练（原始模式）

本节介绍历史 Colab 模式。训练猫步和小跑的新课程请使用[双工作树启动说明](CONTACT_COURSE.md#启动)。

先用 `git diff` 和 `git colab pack --include-mjcf` 在本机检查改动和上传文件。只有在允许将简化训练模型传给个人 Colab 时才使用 `--include-mjcf`。这个选项仅附加本地 `assets/t1.xml`，Git 忽略规则保持不变。默认上传当前工作区，包括允许目录下尚未提交的新文件。工作区含敏感信息时先移走它们。项目用 [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) 直接同步，本地 Git 独立管理版本，不需要公开代码或在 notebook 中保存 GitHub 令牌。使用 GitHub 私有仓库时仍然不要上传训练产物或授权文件。

**下列启动命令会消耗账号算力。** 在本机保留终端运行。已有权重时，下面一条命令会申请独立 T4、上传工作区、安装依赖、从本机恢复并追加 32 轮、取回权重与日志、释放 T4。删除 `--resume` 可从头训练。

```bash
./tools/t4.sh --resume --include-mjcf --num-envs 64 --rollout 40 --iters 32 --save-every 8
```

希望固定到某个 Git 版本，或在同一台 T4 上多次修改时，可以改用分步方式。两个流程选一个即可。

```bash
git colab start --gpu T4
git colab push HEAD --include-mjcf
git colab setup
git colab train --num-envs 64 --iters 32 --rollout 40 --save-every 8
git colab pull --metrics
git colab resume --num-envs 64 --iters 8 --rollout 40 --save-every 4
git colab eval --device cuda:0 --seed 101 --steps 300
git colab pull --metrics
git colab stop
colab usage
```

- `git colab push HEAD` 只上传当前提交，使用前先提交希望训练的改动。`git colab push` 直接传工作区。每次推送会验证 SHA-256 并切换源码目录，训练进行中不要推送。新会话和依赖变更后需要 `setup`。
- 训练输出在云端 `/content/t1-runs`，与代码目录分开。每次 `pull --metrics` 校验下载，在本机 `runs/` 中按 SHA-256 保留被替换的旧文件。远端临时盘随会话消失，长训建议分段并经常拉取。
- `resume` 总是上传本机 `runs/latest.pt`，在同一会话追加前也要先拉取。恢复四组网络、优化器和归一化统计，重新初始化仿真。轮数为**追加量**。布局种子、玩具数、步态参数、网络宽度与轮阻尼沿用存档。更改这些参数请从头训练。新会话的指标文件仅含本次训练，旧文件保留在本地。
- 一键脚本在下载连续失败两次时会保留 T4 以便取回结果，仍会计费。中断、断网或异常退出后立即用 `git colab status` 和 `colab sessions` 核实状态。必要时运行 `git colab pull --metrics`，随后 `git colab stop`。脚本没有自动计时上限。
- 会话状态位于本仓库的 `.git/colab`，名称为 `t1-foothold`。上传清单限定在 `assets/`、`t1/`、`qyro_t1/`、`tests/`、`tools/` 及少量顶层文件，排除隐藏文件、常见密钥、虚拟环境、日志和权重。

## 从哪里改实验

| 文件 | 内容 |
| --- | --- |
| [资产说明](assets/README.md) 与 [robot.py](t1/robot.py) | T1-V2 原始型号，12 个腿部动作，两个无驱动后轮，默认被动阻尼 0.5 |
| [gait.py](t1/gait.py) | 对角小跑时钟。频率 1.65 Hz、支撑占比 60%、奖励目标速度 0.20 m/s、平地抬脚奖励目标 79 mm |
| [leg_ik.py](t1/leg_ik.py) 与 [foothold_safety.py](t1/foothold_safety.py) | 训练与诊断使用的几何目标、轮廓与运动学可达性检查 |
| [deploy.py](t1/deploy.py) 与 [export_policy.py](tools/export_policy.py) | 独立策略的扫描、推理和动作换算，及 TorchScript 导出入口 |
| [course.py](t1/course.py) | 场长 2.6 m，`straight` 宽 1.1 m，`fan` 宽 2.2 m。相同几何产生碰撞体、1.5 cm 高度网格与三维距离查询 |
| [task.py](t1/task.py) 与 [sim.py](t1/sim.py) | 时钟进入观测和奖励。固定 home 加归一化动作换算关节目标。物理步长 4 ms，每 5 步控制一次。用求解器接触力提取落足 |
| [ETH 模块对应关系](t1/eth/PROVENANCE.md) 与 [learner.py](t1/learner.py) | 复用 ANYmal 地形查询，适配接触冲量世界模型、四足落点预测、策略、价值网络及事件截断回报。预测落足点周围每足查询 9×9 网格 |

新课程通过 `tools/contact_course.sh` 启动，正式计分从起跑线出发。预热使用场内与起点混合采样，正式策略更新从当前采样批次取起点，世界模型训练窗口为 8 步，CUDA 计时训练每批 4096 条想象轨迹，BPTT 固定 32 步。预热和固定扫描期保留 200 行模型监督缓存。固定场地训练使用单个布局，历史入口 `tools.timed_train` 按时间分段切换场地。[首碰终止课程](START_HERE.md#首碰终止课程如何升降级)按起跑线回合的无碰撞到达率升降级，约 65% 的重置从无初始玩具碰撞的场内位置出发。可用 `--start-line-only` 强制从起点出发。玩具不滚动，地形来自仿真真值，轮缘与地形法向接触为近似。权重仅供仿真实验。

## 怎样判断是否进步

`action_rms` 表示归一化动作的均方根。`plan_valid_rate` 衡量几何目标的有效比例。两者都不能替代实测落地精度或通关率。

评测从起点出发。以足端纵向位置在 0.30 到 2.90 m 内且由离地转为接触的事件计数。接触按该控制周期平均竖直力大于 2 N 判定，后轮仅使用地面和玩具的底部支撑。`field_toy_rate` 为落地周期内该足与玩具产生大于 0.5 N 接触的比例。`field_precise_rate` 还要求该足没有上述接触、足底采样最高点不超过 6 mm、有有效目标且距参考落点不超过 5 cm。新版 9×9 配置另报告 1 cm 精度和落地轮廓重叠率。无有效落地时显示 null。训练中从场内起步达到终点不能证明从起点走完全程。

请使用固定的留出种子、起点和两个起始相位（0 和 0.5），分别报告首碰、前进距离、跌倒和无碰撞到达。相同后端和场地上进行配对评估。本仓库不含历史评估记录。

## 换电脑

安装、环境注册、训练和 Colab 配置见 [START_HERE.md](START_HERE.md)。
