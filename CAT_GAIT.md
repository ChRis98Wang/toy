# T1 四拍猫步实验

本分支在严格仿真入口增加 `--gait cat`。新训练省略这个参数时仍使用 `trot`。保留原来的直行终点、0.20 m/s 步态目标速度、`stable-progress` 奖励权重、落足点硬筛、五个物理子步和 0.5 N 玩具碰撞终止。起跑相位为 0 和 0.5。没有引入转向任务或速度规划器。

新策略用[五维终点指令和世界坐标 IK 参考](README.md#世界坐标落足与五维终点指令)。FPM 读取含指令的 56 维本体观测。摆腿时按实时机身位姿求三维 IK，计划触地后 80 ms 内平滑回到猫步支撑动作。Actor 在参考上叠加 12 维补偿，训练不再使用 Teacher 动作 MSE。本分支四拍猫步也使用 9×9 扫描，Actor 为 396 维，Critic 为 453 维。旧 54 维本体与指令的权重仅可评估。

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

## 服务器开始新实验

下面的命令从已有 Toy 仓库根目录执行，保留原训练目录。假定原仓库已有合规的本地简化模型及可用的 CUDA 环境。首次创建独立工作树时执行一次。

```bash
TOY_ROOT="$(pwd -P)"
git fetch origin experiment/trot-progress
git worktree add --detach ../toy-cat FETCH_HEAD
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

如果没有可用环境，按 [安装说明](START_HERE.md) 使用 `bash install.sh cu128`。先用新目录小规模试跑，核对日志的 `gait` 为 `cat`。

```bash
PILOT="runs/cat-pilot-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m tools.strict train --device cuda:0 --gait cat \
  --reward-profile stable-progress --dr-profile off --limit-n 0.5 \
  --toys 16 --seed 7 --num-envs 64 --rollout 40 --iters 1 --out "$PILOT"
```

### 成功率课程

以下配置每轮 512 × 40 = 20480 个样本。由操作者确认 GPU 时间，预算单位为秒，最大 86400。课程从 16 个玩具开始，按[起跑线回合的无碰撞到达率](START_HERE.md#首碰终止课程如何升降级)升降级。下面从头训练，保留默认混合起点。不要传入对角步的 `--resume`。

```bash
read -r -p '本次课程总预算（秒） ' BUDGET
OUT="runs/cat-course-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m tools.strict_timed --device cuda:0 --gait cat \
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
- 默认保存本地 NPZ，包含 IMU、14 关节、命令相位、接触、动作，以及策略回合实际使用的输入（新版 396 维，旧版按存档读取）。只需概要时可用 `--no-trace`。

只看参考动作可运行 `./play.sh --reference --gait cat --toys 0 --limit-n 0.5 --once`。对照策略可运行 `./play.sh --checkpoint "$B" --toys 16 --seed 101 --limit-n 0.5 --once`。模型、权重、日志和轨迹都留在本地。
