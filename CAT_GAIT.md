# T1 四拍猫步实验

## 精准落地猫步 cat-smooth

适用于 `experiment/cat-gait` 分支。[继续行走课程](CONTACT_COURSE.md)的 `tools/contact_course.sh` 和别名 `tools/precision_course.sh` 都使用 396 维 Actor 和 453 维 Critic。首次运行从头训练。续训或迁移初始化只接受匹配的 `world_ik_v1` 存档。旧 54 维本体与指令的权重仅可用原步态评估。继续行走课程默认使用渐进档位，保留原有碰撞事件统计。BPTT 固定 32 步，WM 窗口 8 步，训练时每批 2048 条想象轨迹。

新策略用[五维终点指令和世界坐标 IK 参考](README.md#世界坐标落足与五维终点指令)。FPM 读取含指令的 56 维本体观测。摆腿时按实时机身位姿求三维 IK，计划触地后 80 ms 内平滑回到猫步支撑动作。Actor 在参考上叠加 12 维补偿，训练不再使用 Teacher 动作 MSE。

手动运行 `tools.strict train` 或 `tools.strict_timed` 时，从头训练默认选用 `cat-smooth`，旧命令中的 `--gait cat` 也会启动新版。评估旧权重时省略 `--gait`，程序会从存档恢复步态。

- 每只脚在[预热和固定扫描阶段](CONTACT_COURSE.md#预热与轮端动力学)以名义位置为中心，之后以 FPM 预测点为中心，观察 20 cm × 20 cm 的 9×9 高程，点距 2.5 cm。FPM 预测落在哪里，目标点通过足底轮廓与可达性硬筛。前足半径 22 mm，后轮按 140 × 30 mm 矩形处理，各增加 2 mm 余量。起摆后将选中的目标锁在世界坐标中，保留到计划落地后 80 ms。离散候选索引不求导，起摆位姿对该点的影响可求导。
- 四拍顺序不变，周期频率 0.86 Hz。平地抬脚指令 85 mm，遇到障碍可额外抬高最多 45 mm。允许摆腿从玩具正上方经过，起摆时在起落点之间的条带上采样地形高度。原有三维近碰和实际接触代价继续生效。
- 落地奖励在每个控制步末计算足底到玩具边缘的水平间隙。前脚半径按 22 mm，后轮用沿航向的五个采样点近似。距离场网格为 1 cm，期望间隙为 12 mm。每脚代价为 `[max(c_new - c_old, 0) + 0.10 × c_new] × softplus((0.012 - gap_m) / 0.014)`。仿真用五个子步平均竖向力大于 2 N 的承重标记，未承重时该项为零。想象用 WM 接触概率，忽略概率下限噪声。落地重叠不发正落足奖励。控制器还约束落点误差、着地竖向速度及连续承重的前脚水平滑动，后轮可滚动。

### 手动启动

在已有合规模型和 Python 环境的 Toy 仓库根目录，首次创建实验工作树时执行以下命令。

```bash
ROOT=$(pwd -P)
git fetch origin experiment/cat-gait
git worktree add --detach ../toy-cat-precision FETCH_HEAD
cd ../toy-cat-precision
mkdir -p assets
ln -s "$ROOT/assets/t1.xml" assets/t1.xml
ln -s "$ROOT/.venv" .venv
```

先小规模验证，再由操作者确定正式训练的预算秒数。每次启动写入独立目录，终端会打印路径。

```bash
DEVICE=cpu NUM_ENVS=8 bash tools/contact_course.sh 5
read -r -p '正式训练预算秒数（1 至 86400） ' BUDGET
bash tools/contact_course.sh "$BUDGET"
```

### 评估和反传检查

先设定 OUT 为本次新训练打印的目录。下方评估使用独立输出目录。

```bash
read -r -p '训练输出目录 ' OUT
EVAL=$(mktemp -d "$OUT/check-XXXXXXXX")
.venv/bin/python -m tools.strict eval --device cpu --toys 16 --seeds 101 102 108 \
  --steps 900 --limit-n 0.5 --continue-on-contact --checkpoint "$OUT/latest.pt" \
  --no-trace --output "$EVAL/field.jsonl"
.venv/bin/python -m pytest -q tests/test_cat_bptt.py tests/test_precise_gait.py
.venv/bin/python -m tools.strict eval --device cpu --gait cat-smooth --toys 0 \
  --steps 900 --seeds 101 --continue-on-contact --output "$EVAL/flat.jsonl"
.venv/bin/python -m tools.check_cat_bptt "$OUT/latest.pt" \
  --trace "$EVAL/flat-traces/toy-000-000-seed-101-lane-000.npz"
```

训练中同时查看 `field_precise_1cm_rate`、`field_landing_overlap_rate`、`field_toy_rate` 和 `stance_slip_mps`。评估汇总中前两项对应 `precision_1cm_rate`、`landing_overlap_rate`。三项比例都以玩具区实际落地足次为分母，分别衡量安全且误差不超过 1 cm、落地轮廓几何重叠、落地控制步内该足实测碰玩具。全回合另外看无碰撞到达率、碰撞次数和峰值力，避免遗漏摆腿、小腿和机身擦碰。

单元测试只留下第 32 步的坏落地代价，比较自动求导与中心差分，另在第 16 步注入坏落地或终止，检查后续代价的梯度是否截断。权重探针把 32 个空场参考姿态平移到玩具边缘，保留实际 WM 输出和事件门控，分别检查末步落地及承重代价到早期动作和 Actor 的梯度。探针验证梯度路径，任务表现需用独立回合评估。

## 原四拍猫步 cat

下文保留旧版 5×5 猫步作为对照，原有 strict 命令会在首次超限接触时结束回合。

下表列出旧存档的步态设置。原版本使用直行终点、0.20 m/s 固定速度指令、`stable-progress` 奖励权重、落足点硬筛、五个物理子步和 0.5 N 玩具碰撞终止。起跑相位为 0 和 0.5。没有引入转向任务或速度规划器。

## 参考时钟与动作

| 项目 | 原对角步 trot | 四拍猫步 cat |
|---|---|---|
| 相位 0 开始的摆腿顺序 | 左前与右后 → 右前与左后 | 左后 → 左前 → 右后 → 右前 |
| 同一条腿的周期 | 0.606 s | 1.250 s |
| 每腿支撑占比 | 60% | 80.75% |
| 每次摆动时长 | 242 ms | 241 ms |
| 两拍之间四脚同时支撑时长 | 61 ms | 72 ms |
| 计划同时支撑腿数 | 2 或 4 | 3 或 4 |
| 逆运动学竖直抬升指令峰值 | 79 mm | 125 mm |

原始猫步直行参考每 2 s 一个周期，每拍 385 ms 摆腿、115 ms 换重。保留拍序和比例，适配 900 控制步内通过 3.12 m 终点的任务。猫步增加随相位变化的横向移重，前脚提前完成前伸再落下。名义落脚点按各腿着地时的正运动学计算。后轮继续被动转动。

指令抬升量和实际净离地高度有差异。实测足高看轨迹的 `foot_pos_world_m`，支撑看 `contact_after`。不要将时钟标记当成接触测量。

## 精准猫步的首碰终止实验

下面的命令从已有 Toy 仓库根目录执行，保留原训练目录。假定原仓库已有合规的本地简化模型及可用的 CUDA 环境。首次创建独立工作树时执行一次。

```bash
TOY_ROOT="$(pwd -P)"
git fetch origin experiment/cat-gait
git worktree add -b experiment/cat-gait ../toy-cat FETCH_HEAD
cd ../toy-cat
```

同一台服务器可复用原仓库的合规模型和已安装环境。在同一终端继续执行。

```bash
ln -s "$TOY_ROOT/assets/t1.xml" assets/t1.xml
ln -s "$TOY_ROOT/.venv" .venv
test -s assets/t1.xml && test -x .venv/bin/python
nvidia-smi
bash tools/local.sh test
```

如果没有可用环境，按 [安装说明](START_HERE.md) 使用 `bash install.sh cu128`。先用新目录小规模试跑，核对日志的 `gait` 为 `cat-smooth`。

```bash
PILOT="runs/cat-pilot-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m tools.strict train --device cuda:0 --gait cat-smooth \
  --reward-profile stable-progress --dr-profile off --limit-n 0.5 \
  --toys 16 --seed 7 --num-envs 64 --rollout 40 --iters 1 --out "$PILOT"
```

### 新版猫步的首碰终止课程

以下配置每轮 512 × 40 = 20480 个样本。由操作者确认 GPU 时间，预算单位为秒，最大 86400。课程从 16 个玩具开始，按[起跑线回合的无碰撞到达率](START_HERE.md#首碰终止课程如何升降级)升降级。下面从头训练，保留默认混合起点。不要传入对角步的 `--resume`。

```bash
read -r -p '本次课程总预算（秒） ' BUDGET
OUT="runs/cat-course-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m tools.strict_timed --device cuda:0 --gait cat-smooth \
  --num-envs 512 --rollout 40 --dr-profile off --reward-profile stable-progress \
  --limit-n 0.5 --seconds "$BUDGET" --budget "$BUDGET" --out "$OUT"
```

需要分段时，仅将 `--seconds` 设为本段时长，`--budget` 保持原总预算。下一段加 `--resume "$OUT/latest.pt"` 并指定全新输出目录。续训会核对步态、源码、runner、预算、DR、奖励版本和力阈值。

## 配对评估

评估和回放自动读取权重里的步态，旧权重缺少步态名时按对角步处理。不同步态分两次评估，保持种子、起点、时长、DR 和阈值一致。替换以下两个权重路径，或分别传入各自的实际路径。

```bash
A=/path/to/trot/latest.pt
B=/path/to/cat/latest.pt
PAIR="runs/gait-eval-$(date +%Y%m%d-%H%M%S)"
for gait in trot cat; do
  pt="$A"
  if [[ "$gait" == cat ]]; then pt="$B"; fi
  .venv/bin/python -m tools.strict eval --device cpu --gait "$gait" \
    --checkpoint "$pt" --toys 0 16 64 --seeds 101 102 103 --steps 900 \
    --dr-profile off --limit-n 0.5 --output "$PAIR/$gait.jsonl"
done
```

查看各自的 `*-summary.json`，先分开看 `policy` 和 `reference`，再按起步相位检查。优先比较 `clean_goals`、`mean_x_m`、首碰部位、跌倒、`target_blocked` 和落点精度。每次卸载后再承重都可产生触地事件，触地次数不一定等于迈步次数。

- `support_steps` 按 0 至 4 条受力腿统计控制步数。单腿按五个物理子步的平均竖直力大于 2 N 判定承重。玩具碰撞仍按任一物理子步超过 0.5 N 判定。
- `three_plus_rate` 是三腿或四腿承重步数占总控制步数的比例。长回合贡献更多样本。
- `swing_unloaded_rate` 是时钟要求摆动的腿次中实测未承重的比例。无摆动样本时为 null。
- 默认保存本地 NPZ，包含 IMU、14 关节、命令相位、接触、动作，以及策略回合实际使用的输入（新版精准猫步 396 维，旧版按存档为 394、170 或 154 维）。只需概要时可用 `--no-trace`。

只看参考动作可运行 `./play.sh --reference --gait cat --toys 0 --limit-n 0.5 --once`。对照策略可运行 `./play.sh --checkpoint "$B" --toys 16 --seed 101 --limit-n 0.5 --once`。模型、权重、日志和轨迹都留在本地。
