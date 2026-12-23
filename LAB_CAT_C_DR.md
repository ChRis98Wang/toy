# C 组 · Isaac Lab 3.1 · Cat 和高速 Trot 精准落足教师

在原分支 `experiment/isaaclab-3.1-cat-c-dr` 中用 `tools.strict_timed --lab-task` 选择教师。两者都由 Isaac Lab 的 SimulationContext 驱动 MuJoCo Warp，沿用 TGI、FPM、轮端多接触 WM、四足各 9×9 高程、世界系 IK 参考加策略补偿、`stable-progress` 和碰撞后继续的渐进课程。

| 任务名 | 步态 | 可选参考速度（m/s） | 新训练默认值 |
|---|---|---|---|
| `cat-waypoint-c-dr` | 四拍 cat-smooth | 0.20 至 1.00，每档 0.10 | 无指定时固定 0.20，指定高于 0.50 时默认自适应爬坡 |
| `trot-waypoint-c-dr` | 对角 trot-precision | 0.60、0.80、1.00 | 自适应，起始档 0.60，最高档 1.00 |

每次采样的航点在水平 112° 视场内选取，同时约束前进方向和场地侧边界。若朝向导致无可行交集，使用向场内的恢复方向。采样不查询玩具位置。最后引导点在 x=3.27 m，判定仍为机身 x>3.12 m，教师时限 18 s。旧路线可用 `--fan-fov-deg 60 --finish-lead-m 0` 复测。新任务默认 `--toy-shapes rich`，采用方块、圆柱、球、两个方向的长条、扁圆盘与三种方向的胶囊体。相同种子保持玩具中心不变。旧形状用 `--toy-shapes classic`。

训练后见[按难度和逐足评估](EVAL_TEACHER.md)及 [Lab Play](LAB_PLAY.md)。

| 固定设置 | 作用 |
|---|---|
| `deploy`、`timed` | 逐环境物理参数、五个 4 ms 子步的延迟 PD 力矩进入 WM。每个控制步 20 ms。 |
| `risk_feedback=on` | 保留几何 ContactRisk 的拟合与想象扣分。接触概率头只读间隙。可选的 closing 重碰头另读接近速度及回合物理参数。 |
| `event_weight=3.75` | 每个新接触事件的权重。继续使用 0.5 N 接触阈值、每回合 ≤2 次且峰值 ≤60 N 的轻碰标准。 |
| WM 8 步、BPTT 32 步 | 监督拟合与想象共享 PD 和物理编码器。Actor 更新冻结 WM 参数，同时保留经由状态、动作和接触的梯度。 |

## Cat 对照的来源

沿用 C 的成熟策略和课程进度。A 与 C 相同的主动 Risk 路径参与策略反传。B 的 Shadow 只用来设计旁路统计，在同一段想象轨迹上加回显式风险扣分，不再单独训练 B。保留真实接触、事件、冲击、滑移及步态代价。固定事件权重和课程门槛，优先检验引入物理域后能否减少真实冲击，同时保持到达率。

不平均 A、B、C 的网络权重。不同布局、难度和训练时长的统计只能用来选起点。正式对照应固定玩具数、留出布局、起步相位和 deploy 随机序列，比较迁移前后的策略。

## 1. 拉取和准备

在已有 Toy Git 仓库根目录执行，假定当前终端已经激活 [Lab 3.1 专用环境](requirements-lab31.txt)。也可以将 `PY` 设为已有 Lab 虚拟环境中 python 的绝对路径。私有模型可从旧的 Lab 工作目录链接，保持原文件位置。

```bash
PY=$(command -v python)
model=$(realpath assets/t1.xml)
branch=experiment/isaaclab-3.1-cat-c-dr
test -s "$model" &&
git fetch origin "$branch" &&
git worktree add --detach ../toy-lab-cat-c-dr FETCH_HEAD &&
cd ../toy-lab-cat-c-dr &&
ln -s "$model" assets/t1.xml
git log -1 --oneline
```

共享桌面的 4090 先试 1024 环境。使用已分配的 GPU，下面以 GPU 0 为例。调度器已做隔离时保留原绑定。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export WARP_CACHE_PATH="$HOME/.cache/warp-toy-lab31"
mkdir -p "$WARP_CACHE_PATH"
export TOY_CUDA_GRAPH=1 TOY_COMPILE=1 TOY_FUSED_WM=1 TOY_NET_PRECISION=fp32
export WM_BATCH=1024 IMAGINATION_BATCH=4096 IMAGINATION_MICROBATCH=2048
envs=1024
"$PY" -c 'import torch, warp, isaaclab; assert torch.cuda.is_available() and warp.is_cuda_available(); print(torch.cuda.get_device_name(0))'
```

## 2. 先测 64 玩具、双图和换场

```bash
check="runs/check-cat-c-dr-$(date +%s)"
"$PY" -m tools.strict_timed --lab-task cat-waypoint-c-dr --device cuda:0 --lab-graph \
  --num-envs "$envs" --rollout 40 --seconds 3600 --max-iters 20 \
  --lab-rebuild-check --wm-only-iters 1 --fpm-bootstrap 6 --out "$check" &&
"$PY" -m tools.check_lab_run "$check" --lab-task cat-waypoint-c-dr \
  --num-envs "$envs" --min-iters 20 --require-rebuild
```

仅 C 的换场短测从 64 玩具开始。第 7 轮重建场景，同时切换到 FPM 中心。检查 `PASS`、两阶段稳定回放、`wm_dr` 及整卡空闲显存采样。该测试不能保证更大场景的显存余量。若 Actor 想象显存紧，先将微批改成 1024，总起点仍为 4096。若 Warp 在分配碰撞缓存时失败，降低并行环境数。重新用新目录做短测。正式命令采用验收通过的环境数和微批。短测权重仅用于验收。

## 2.1 高速 Trot 从零训练

按第 1 节设置环境变量。在第 2 节短测的两行命令中都把 `cat-waypoint-c-dr` 改成 `trot-waypoint-c-dr`，并在训练命令加 `--speed-ramp-windows 0` 检查最高档。正式训练单独开目录，不加载 Cat 权重。

```bash
out="runs/trot-precision-$(date +%s)"
"$PY" -m tools.strict_timed --lab-task trot-waypoint-c-dr --device cuda:0 --lab-graph   --num-envs "$envs" --rollout 40 --seconds 86400 --teacher-speed 1.0   --speed-ramp-windows 3 --adaptive-speed --precision-weight .25 --toy-shapes rich --out "$out"
```

每完成 3 个布局把参考档从 0.60 提到 0.80，再到 1.00 m/s。换档由已结算的布局数驱动，与玩具课程是否升档独立。换档清空投票，重建场景、回放缓冲和图。最高档为 3.20 Hz、支撑占比 60%，单腿摆动 0.125 秒，约 6 个控制步。单档内步频固定。根据航向对齐程度和四足名义落点的最小净空调节落脚前瞻与速度奖励，目标可降至本档的一半。关闭调速用 `--no-adaptive-speed`。监测 `teacher_speed`（当前档）、`teacher_speed_cap`（最高档）、`pace_mps`（调节后的目标）和实测前速。目标值不代表实际跑速。

精度项只在预定着地附近、已锁定且可达的有效目标、无玩具重叠并有承重时给分，随误差 e 按 `1/(1+(e/0.02m)²)` 衰减。检查 `precision_reward` 和 `imagined_precision_reward`。以留出场地的到达率、1 cm 与 5 cm 命中率、踩玩具率及滑移共同衡量效果。

## 2.2 Cat 从现有 C-DR 教师逐步提速

按第 1 节设置环境变量，分别将 `LAB_C_PT` 指向已完整保存的 Cat 存档。延续超时实验时设 `weights=(--deadline-weight 3)`，延续重碰实验时采用下面的设置。只改变速度时，请按旧存档选择玩具形状、扇形角度和末航点偏移。示例沿用旧版场地。新场地改用 `--toy-shapes rich --fan-fov-deg 112 --finish-lead-m .15`。

```bash
weights=(--hard-hit-weight 1)
mkdir -p runs
out=$(mktemp -d runs/c-dr-fast-XXXXXX)
test -s "$LAB_C_PT" && "$PY" -m tools.strict_timed --lab-task cat-waypoint-c-dr \
  --init-from "$LAB_C_PT" "${weights[@]}" --device cuda:0 --lab-graph \
  --teacher-speed 1.0 --speed-ramp-windows 3 --adaptive-speed \
  --toy-shapes classic --fan-fov-deg 60 --finish-lead-m 0 \
  --num-envs "$envs" --rollout 40 --seconds 86400 --budget 86400 --out "$out"
```

`--init-from` 迁移规则见第 3.1 节。只从同一步态的存档迁移。实验参数需显式重传。同一代码和参数中断恢复用 `--resume`。从 0.20 m/s 迁移时每结算 3 个布局加 0.10，24 个布局后到 1.00。换档时重建环境、回放和图，清空升降票数。玩具难度仍按原门槛独立判定。单独验收最高档时可在第 2 节的短测命令中加 `--teacher-speed 1.0 --speed-ramp-windows 0 --adaptive-speed`。正式爬坡须改回 3。

0.50 档及以下保留旧时钟和三足支撑。高速档保持 RL、FL、RR、FR 四拍循环，允许对角两腿在部分摆动时间重叠。前腿信号与旧时钟对齐，后腿每次调档提前 0.03 至 0.04 周期。高速从 0.25 或 0.75 周期的四足着地时刻起步。最高档 3.20 Hz、支撑占比 60%，名义支撑行程 18.75 cm，摆动时间 125 ms。为了保留精确落脚的空间，速度项在自适应目标的 80% 至 100% 之间等分，仍有向前推进奖励。1.0 m/s 是参考指令上限，实际速度取决于策略与场地。按档检查实测前速、滑移、跌倒、落点误差、接触峰力与轻碰达标率。

## 2.3 从 80 玩具 Trot Precision 第 23350 轮续训

在原 Toy 教师仓库根目录激活 Isaac Lab 环境。命令默认读取 `runs/trot-precision-gpu7-50k-20261222-224454/latest.pt`。如果存档在其他位置，给两条命令都加 `--checkpoint "$PT"`。先核对 GPU 分配，下面以物理卡 7 为例。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7
python -m tools.trot_hardhit --check-only &&
python -m tools.trot_hardhit
```

检查模式只校验元数据、模型接口并打印命令。正式入口使用 `--init-from` 开新目录，保留策略、Critic、timed 轮端 WM、FPM、接触概率头和已有的归一化统计。新建优化器与条件重碰头，清空旧窗口投票。原存档保持不变。以该轮种子 2141 为例，新段从种子 2142、80 个 rich 玩具、1.00 m/s 自适应上限开始。保持原存档的接触锥、112° 扇区、末点前移 0.15 m、deploy 随机域、精准落足权重 0.25 和事件权重 3.75。任务成功线和晋级门槛不变。

新段预算 24 小时，1024 环境 × 40 步，WM 批量 1024，想象 4096 个起点、微批 2048，开启物理与 Actor CUDA Graph。新段从第 1 轮计数。前 300 轮仅更新 WM 和 FPM，直接使用已有 FPM 扫描中心。第 301 轮起更新策略、Critic 和风险头，策略学习率 1e-5。第 3000 轮另存 `iteration-3000.pt`。若本段中断，用同版 `tools.strict_timed --resume` 和相同配置恢复，保留新段优化器和课程。

| 入口参数 | 重碰权重 | 想象轨迹中的条件重碰概率 |
|---|---:|---|
| `--mode closing`（默认） | 1 | 每个探针的扫掠最小间隙、最大接近速度和回合物理参数 |
| `--mode gap` | 1 | 旧版三组间隙 |
| `--mode control` | 0 | 关闭重碰项，保留普通接触风险 |

**怎样降低冲击。** 每 20 ms 取五个物理子步的玩具峰力，严格大于 60 N 记一次重碰扣分。条件头仅用发生接触的控制步学习，输出与原接触概率相乘，作为想象中的期望重碰代价。重碰和普通接触样本各超过 16 个后开始混合，两类都达到 64 个后全量生效。Actor 反传时冻结风险头参数，保留经接近速度、间隙和预测状态回到动作的梯度。部署 Actor 的输入不变。

**速度估计的边界。** 沿 25 个探针各自的线性轨迹，前 20 个用四段、其余用两段，取最大正间隙缩减速率，以本探针位移除以时间为上界。模型把速度截到 3 m/s 后取 `log1p`，与同一探针的间隙一起打分，再取最大值。左右对称部位共享系数。回合的平均有效 Kp、地面恢复系数和地面摩擦系数可调整预测偏置。这里估计的是接近玩具的速度，不能直接给出力值或轮胎材料点的滚动速度。实测力标签只用于训练及评估。

**先验收，再决定是否替换教师。** 比较原始权重、新段第 3000 轮和后续存档时，固定 80 玩具、布局、相位、时限、随机域及求解器。每个权重单独输出。例如在训练完成后分别给 `PT` 赋值，再执行

```bash
python -m tools.eval_teacher --checkpoint "$PT" --backend lab --device cuda:0 \
  --levels 80 --layouts 20 --num-envs 10 --seed 980001 --parallel-levels 1 \
  --out "runs/eval-trot80-$(date +%s)"
```

以轻碰达标率、无碰撞到达率、超过 60 N 的回合占比判断改善，核对到达率、实际净速、1 cm 命中率和滑移有无退化。对接近的结果增加留出布局。训练中只在 `hard_risk_samples>0` 时看 `hard_risk_cond_brier`，与同批接触步的常数预测误差 `hard_risk_cond_base_brier` 对照。结合 `hard_risk_mix` 与 `imagined_hard_hit_cost` 确认梯度通路已启用。

## 3. 从旧 mjlab C 迁移

将 `C_PT` 指向旧 mjlab C 的最终存档（第 43637 轮，64 玩具）。命令在已激活的 Lab 环境中执行，使用新目录和独立的 24 小时预算。原始 32 玩具的父存档、A 和 B 的存档与这里的训练配置不同。

```bash
out="runs/c-dr-transfer-$(date +%s)"
test -s "$C_PT" && "$PY" -m tools.strict_timed --lab-task cat-waypoint-c-dr \
  --init-from "$C_PT" --device cuda:0 --lab-graph --num-envs "$envs" --rollout 40 \
  --seconds 86400 --budget 86400 --snapshot-at 10000 --out "$out"
```

保留 Actor、FPM、Critic、ContactRisk 权重及存档下一关卡的难度。加载后使用新布局，清空旧窗口、升降记录和优化器。旧 WM 输入 312 维，新 WM 输入 405 维，重新训练 WM。日志轮次从 1 开始，`init_iteration` 标记来源。FPM 从第一轮提供扫描中心。预热期间更新 WM/FPM，前 300 轮冻结策略和价值网络。第 301 轮从 Actor 学习率 1e-5 开始，接触与步态系数保持 1。核对 `lab_c_transfer=true`、`init_wm_transferred=false` 和 `fpm_active=true`。

本分支正式训练中断后，使用同版本、同预算的 `--resume "$out/latest.pt"`，去掉 `--init-from` 并另指定新输出目录。恢复模型、优化器和课程，重新建立仿真场景和图。旧版 C-DR 存档用下方的迁移方式。

### 3.1 从 Lab C-DR 迁移，检验超时问题

将 `LAB_C_PT` 指向已启用 FPM、Risk 和完整代价的 Lab C-DR 权重。训练从存档的下一场景开始，保留课程难度和五套网络权重，包括兼容的 timed WM。新实验清空优化器、窗口票数和轮次，默认仍预热 300 轮。核对 `lab_c_transfer=true`、`init_wm_transferred=true` 和 `fpm_active=true`。

```bash
out="runs/c-dr-deadline-$(date +%s)"
test -s "$LAB_C_PT" && "$PY" -m tools.strict_timed --lab-task cat-waypoint-c-dr \
  --init-from "$LAB_C_PT" --deadline-weight 3 --device cuda:0 --lab-graph \
  --num-envs "$envs" --rollout 40 --seconds 86400 --budget 86400 --out "$out"
```

对照组使用同一权重、新目录和 `--deadline-weight 0`。默认值为 0，`--resume` 继承存档值。实验组的 3 是待验证的起始权重。正式跑前在第 2 节的双图短测命令中也加上该选项。

18 秒内通过 3.12 米，要求平均净前速超过 0.173 m/s。对扇形航点，按 0.19 m/s 的净前速估算剩余进度预算。每步算出落后距离 `L = max(3.12 − x − 0.19 × 剩余秒数, 0)`，再算 `Φ = L² / (L² + 0.20²)`。仿真与想象共用额外奖励 `权重 × (Φ步前 − Φ步后)`，步后倒计时减少 20 ms。按时行进时该项为零，逐渐落后会扣分，追回差距才可拿回分数。摔倒、出界或外部失败按步后 Φ 为 1 处理。终点、时限、步态目标速度、事件权重和升级门槛保持原值。该信号只用于训练，Actor 不增加绝对位置输入。

按相同留出布局、玩具数及随机域比较超时率、出界率、航点命中、轻碰和无碰撞到达。查看 `route_deadline_lag_m`、`route_deadline_late_share`、`route_deadline_reward` 和 `imagined_deadline_reward`。若超时减少却以抄近路或增加冲击为代价，保留对照组。

### 3.2 从 fresh 64 玩具存档迁移，检验重碰惩罚

将 `LAB_C_PT` 指向 `c-dr-fresh-1797834174` 第 26638 轮的 `latest.pt`。两组都用第 1 节的环境设置和同一份权重，分别运行下方命令。实验组用 `weight=1`，对照组用 `weight=0`（默认值），两组均关闭超时附加项。实验组先在第 2 节短测中加入 `--hard-hit-weight 1 --deadline-weight 0`。

```bash
weight=1
out="runs/c-dr-fresh64-hard${weight}-$(date +%s)"
test -s "$LAB_C_PT" && "$PY" -m tools.strict_timed --lab-task cat-waypoint-c-dr \
  --init-from "$LAB_C_PT" --hard-hit-weight "$weight" --deadline-weight 0 \
  --device cuda:0 --lab-graph --num-envs "$envs" --rollout 40 \
  --seconds 86400 --budget 86400 --out "$out"
```

两组都按第 3.1 节迁移五套网络。权重大于零时，若存档有同类型的 `hard_risk` 就一并迁移，否则新建条件风险头。`--resume` 继承同版本存档的权重设置。每个 20 ms 控制步在五个子步中取玩具接触峰力，超过 60 N 则额外扣一次 `权重 × 接触系数`。同一持续接触若连续三步超限会扣三次，原有新接触事件计数保持不变。

条件头只用发生接触的步拟合。想象时以 `P(接触 > 0.5 N) × P(峰力 > 60 N | 接触)` 估计重碰概率，按两个头的混合系数逐步引入扣分。对照 `hard_hit_rate`、`predicted_hard_hit_rate`、`hard_risk_brier` 和 `imagined_hard_hit_cost`。若 `hard_risk_samples=0`，该轮无法评估条件概率。

60 N 是单回合轻碰标准，还需到达且事件数不超过 2。64 玩具课程中的 160 N 是窗口内各回合峰力的均值上限。用同一批留出布局、相位和 deploy 随机序列比较轻碰达标率、无碰撞到达率、到达率、超时率与到达回合中峰力超限的占比，避免把减速导致的接触减少误判为避障改善。

## 4. 确认随机域已参与学习

重置时额外检查左右后膝内侧圆柱。在两中心连线方向投影两条轮轴和圆柱半径、半宽，投影间隙不足 1 mm 就沿用该环境的标称出生姿态。这个保守检查可能舍弃少数实际未碰的姿态，只处理重置时的关节随机偏移，保留轮速、质量、摩擦、PD 与延迟抽样。正常行走时不限制动作，也不改变接触求解。可在 `dr_resolved.json` 的首批环境读回中检查 `initial_rear_hub_guard`。

每个环境在自动重置前保存旧回合的 187 维物理快照。24 维静态力矩上下限用于限幅，其余 163 维经 64 隐层编码为 32 维。输入包括实际电机增益、偏置、质量、惯量、质心、负载、关节被动参数、地面摩擦和恢复系数目标、滚动摩擦及轮惯量。指令延迟通过五个子步的切换和 60 维去均值力矩序列显式输入。WM 首层接收 312 + 32 + 60 + 1 维。监督窗口内只编码一次，跨重置的损失会被屏蔽。命令历史仍逐步更新。

Actor 保持 396 维。观测偏置、噪声和感知延迟沿观测通道作用。初始状态通过当前状态反映，未来推扰不会提前提供给模型。具体工程范围见 [deploy 参数](DEPLOY_DR.md)。时序 PD 采用子步匀速近似，真实碰撞和滑移响应由 WM 学习。

| 日志 | 检查项 |
|---|---|
| `metrics.jsonl` | `physics_dim=187`、`wm_input_dim=405`、`actor_input_dim=396`。检查 `wm_dr_latent_std` 与裁剪后的 `wm_dr_encoder_grad`，注意持续为零的异常。 |
| `wm_full_starts`、`wm_weak_starts` | 每轮最后一次 WM 更新采样的满幅、弱扰动起点数。将对应 `wm_full_dyn1_sum` 或 `wm_weak_dyn1_sum` 按窗口求和再除以同组总起点数，得到单步归一化动力学误差。无样本则留空。包含轮碰加采样。 |
| `episodes.jsonl` 的 `dr` | 按回合记录强度、命令与观测延迟、摩擦、滚动阻力臂、左右轮惯量倍率、平均 Kp/Kd 和绝对 PD 偏置均值。可在同一玩具数与布局下对照超时、峰值力和轻碰达标。 |
| `dr_resolved.json` | 每次场景重建时的随机化清单与部分环境读回值。 |

分组损失和非零梯度只能证明训练链路工作。判断动作梯度可靠性时，再按 [物理梯度验证](ISAACLAB_31.md) 比较仿真有限差分，保持布局、动作和相位一致。性能验收用同一组留出种子与相同难度，分别看无碰撞到达、轻碰达标、事件数、峰值和超时。

## 5. 同一次训练里的对照指标

所有指标写入同一个 `metrics.jsonl`。诊断不改变损失，不参与升级投票，不创建第二个 Actor。

* `imagined_shadow_reward` 为每个想象微批按存活步计算，再按存活步数合并的平均奖励，加回显式的 `imagined_contact_risk_cost`。动作、后继状态、真实 Critic 训练和其他扣分不变。它只度量该项的直接大小，不能推断重新训练 B 的表现。
* `risk_brier_skill` 比较当前真实 rollout 更新前的接触概率与本批命中率常数预测。公式为 `1 − Brier / [p(1−p)]`，其中 p 为真实命中率。大于 0 表示优于该常数。没有正样本或没有负样本时留空。该头预测 20 ms 内是否触碰玩具，不预测峰力。
* 每轮到达回合分成 `arrival_gentle`、`arrival_events_only`、`arrival_peak_only` 和 `arrival_both`，依次是达标、仅次数超限、仅峰值超限和两项都超限。按同一布局和课程窗口分别累计。分母用全部完成回合算轻碰达标率，用后三项合计算未达标到达中的峰力超限占比。真实玩具峰力取回合最大值，不用 WM 预测的平均支撑力替代。
* 每 25 轮以及首次策略更新前，抽取当前尚未用于拟合的真实转移。一次最多取 WM 批量个环境，每个环境一个时间点，固定状态、动作、上一目标角和地形。诊断在图外运行，无反传，不消耗训练随机数。有异常环境的轮次跳过，少于两个环境时不做错配对照。

| 同批单步归一化动力学均方误差 | 改动 |
|---|---|
| `wm_probe_dyn1` | 按原环境的正确物理参数预测 |
| `wm_probe_swapped_code_dyn1` | 仅轮换 32 维物理编码，保留自己的显式 PD、延迟和轮参数 |
| `wm_probe_swapped_dr_dyn1` | 将编码、物理快照、指令延迟与轮参数按环境一起轮换 |

按 `wm_probe_n` 加权汇总同难度下多个窗口，`wm_probe_nonfinite=true` 的探针作废。若完整错配误差持续更高、只换编码却变化很小，先检查显式 PD 和轮端通道是否已解释主要差异。若两种错配都没有影响，核对域分布、编码器梯度和重置时序。若正确配对持续更好，说明模型利用了当前域信息，仍需留出评估和动作梯度验证。不要用单次预热读数下结论。
