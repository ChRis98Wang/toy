# T1 对角步奖励与摆动避障实验

在 `experiment/trot-progress` 上用 `--gait trot --reward-profile trot-clearance` 开启。省略奖励参数仍使用 `stable-progress`。两组都用原 TGI 学习器、154 维 Actor 输入、相同的世界模型、FPM、Critic、事件截断和回报计算。没有碰撞概率网络。时钟保持 1.65 Hz、60% 支撑占比，固定前进指令 0.20 m/s。终点与 play 中的标记保持一致。

## 奖励与老师

- 每 20 ms 以 4 mm 为目标位移。稳定前进的奖励上限从 1.5 提到 1.875，保留倒退扣分。存活和时钟奖励按实际有符号位移缩放。静止拿一半，前进 4 mm 拿满，倒退 4 mm 降为零。跌倒、越界、目标无解或实际碰撞的失败步清零这三项。
- 在原有接近玩具的代价上增加前脚和前小腿的代价。估计间距为 20 mm 时额外扣 0.24 分，平滑上限 0.48 分。前肢在每步的 25%、50%、75%、100% 位置采样。使用高度图和球形近似估算，接触终止仍由五个 4 ms 物理子步中任一实际玩具接触力超过 0.5 N 触发。
- 前脚候选落点同时考虑落点后方 35 mm 的支撑情况。保留几何边界硬筛和无解时的 `target_blocked`。成功率课程的老师在起摆时沿足底到落点采样，本次摆动保持对应高度。空旷处回到 79 mm 标称抬升，遇障时前脚指令峰值可达 121 mm。实际足高仍取决于跟踪。
- `tools.strict train` 只用奖励训练策略，适合等样本对照。`tools.strict_timed` 还启用原有老师监督，适合复现服务器课程。策略评估时只执行网络残差与时钟参考动作。跑 `--guidance` 才额外评估老师。

## 服务器试跑

从已有 Toy 仓库根目录执行。保留原目录和旧实验，以下工作树只需创建一次。复用同机已获许可的简化模型和已安装 cu128 环境。

```bash
ROOT="$(pwd -P)"
git fetch origin experiment/trot-progress
git worktree add -b experiment/trot-progress ../toy-trot-progress FETCH_HEAD
cd ../toy-trot-progress
ln -s "$ROOT/assets/t1.xml" assets/t1.xml
ln -s "$ROOT/.venv" .venv
test -s assets/t1.xml && test -x .venv/bin/python
nvidia-smi
bash tools/local.sh test
```

先用固定的 16 玩具、相同起点和相同样本数验证训练与评估。旧版和新版的输出各用新目录。一轮只验证入口。

```bash
RUN="runs/trot-ab-$(date +%Y%m%d-%H%M%S)"
for PROFILE in stable-progress trot-clearance; do
  .venv/bin/python -m tools.strict train --device cuda:0 --gait trot \
    --reward-profile "$PROFILE" --dr-profile off --limit-n 0.5 \
    --toys 16 --seed 7 --start-line-only --num-envs 64 --rollout 40 \
    --iters 1 --out "$RUN/$PROFILE"
done
```

## 手动启动成功率课程

每轮 512 × 40 个样本，保留混合起点，按[起跑线回合的无碰撞到达率](START_HERE.md#首碰终止课程如何升降级)调整密度。人工确定总预算，单位为秒，最大 86400。日志应显示 `gait=trot` 与 `reward_profile=trot-clearance`。新实验从头启动，旧的 stable-progress 权重仅用于对照评估。等预算的旧版对照只需换成 `--reward-profile stable-progress` 并更换输出目录。

```bash
read -r -p '本次课程总预算（秒） ' BUDGET
OUT="runs/trot-clearance-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m tools.strict_timed --device cuda:0 --gait trot \
  --reward-profile trot-clearance --dr-profile off --limit-n 0.5 \
  --num-envs 512 --rollout 40 --seconds "$BUDGET" --budget "$BUDGET" --out "$OUT"
```

分段运行时，`--seconds` 填本段时长，`--budget` 保持原总预算。续训用同版 `--resume "$OUT/latest.pt"`，另设全新输出目录。升级依据训练布局上的成功率。泛化能力需另用留出布局评估。

## 同场评估

小试权重可直接按下方命令配对。正式比较时把 A 和 B 分别设为旧 Trot 和新课程权重的实际路径。固定评估奖励为 `stable-progress`，让落点精度使用同一套目标。两个起步相位自动配对。先核对 16 玩具，再看 64 玩具。

```bash
A="$RUN/stable-progress/latest.pt"
B="$RUN/trot-clearance/latest.pt"
PAIR="runs/trot-eval-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m tools.strict eval --device cpu --gait trot \
  --checkpoint "$A" "$B" --reward-profile stable-progress --dr-profile off \
  --toys 16 64 --seeds {101..110} --steps 900 --limit-n 0.5 --output "$PAIR.jsonl"
```

- 查看 `*-summary.json` 的 `controller_mode=policy`，按 `checkpoint_index` 区分同名权重。先看 `clean_goals`、`reason_counts`、`mean_x_m` 和 `forward_mps`。速度按总位移除以总控制时长计算。首碰时间和距离只统计有首碰记录的回合。
- `front_foot_first_count`、`front_shank_first_count`、`front_foot_clock_swing_count` 区分前脚、前小腿及前脚摆动相首碰。时钟状态是命令，实测承重见 `contact_after`。对比老师时分别使用两个奖励配置，加 `--guidance` 并比较 `both` 组。
- 默认 NPZ 保留 IMU、14 关节、动作和实际网络输入。新增 `toy_gap_m` 每控制步三列，依次为前脚、前小腿、其余部位各组最小估计间距，单位米。对应刚结束的区间，空场用 0.6 占位。它只用于奖励与离线诊断。只看概要可加 `--no-trace`。所有模型、轨迹和实验记录留在本地。
