# K-Trajectory V4 · 双卡同步蒸馏

[中断恢复与 KL 检查](docs/T1_KL_Recovery.html) · 从完整存档续训使用 `python tools/resume_k_trajectory.py --help`。下方新建命令保留原行为。

[网络、相位衰减与梯度报告](docs/T1_V4_Full_Swing.html) · [V3 基线](K_TRAJECTORY_RISK.md)

单机两张空卡同步训练一个 compact 学生。固定 Teacher V2 #5000 的快照和 SHA256。训练教师来自 Trot Precision #24361 的 96 玩具迁移，保留 V2 的轮轴壳避碰和摆腿规划。原教师仍是历史参照，两者尚未完成同场鲁棒性比较。教师存档来自 mixed-v2，学生沿用单几何 rich 前方方阵、4 至 80 玩具、deploy 与 ToF V25。没有把复合玩具当成单几何复制进训练。

## 启动

在独立工作区使用原 Toy 训练环境，接入原私有简化 assets/t1.xml。设置 TEACHER 为 teacher-v2-5000.pt 绝对路径，GPUS 为同机两个空闲物理卡号，例如 2,5。沿用原 MESH 和 PY 设置。检查通过后仅运行一次脚本。不要手动套 torchrun。

```bash
export MODE=sync ENVS=1024 ITERS=50000
export OUT="$PWD/runs/k-v4-sync-$(date +%Y%m%d-%H%M%S)"
bash tools/train_k_v4.sh --plan && bash tools/train_k_v4.sh --run
```

--plan 不启动 GPU。--run 复查卡空闲和占用锁，拒绝重复输出目录。后台启动一个协调进程，每卡一个仿真进程。故障查看日志，不能仅凭启动 PID 判断正在训练。学生从零开始，不加载旧学生或优化器，不自动做中间评估。每卡 1024 个环境、128 步，一轮共 262144 步。两卡初始布局种子为 31517 和 1031520。跨卡合并有效样本、梯度、优势矩及课程统计，用较大 KL 做回退。只在主进程保存一套学生权重。

```bash
tail -n 8 "$OUT/normal/train.log"
python3 tools/k_training_check.py "$OUT/normal/train" --last 100
```

主日志 normal/train/metrics.jsonl 里确认 world_size 为 2、global_envs 为 2048、layout_seeds 不同。回合为全局统计，物理轨迹各头和动作探针按进程记录。另一进程写 normal/train/rank-01/worker.jsonl，可单独交给同一检查脚本。不要把两份全局回合再次相加。

## 一次写入，支撑清空

- 每腿比较 5 个位置 × 2 种摆腿高度。时序风险与轨迹风险独立。足底承重踩玩具、200 ms 整腿碰玩具、同腿玩具重碰三项权重 1、1、2，除以 4 得分。风险分数与物理标签均截断。普通地面冲击不计。
- 历史 12 个已完成布局批次至少 8 个有效、累计 64 个可比较起点，按有效批次平均排序不低于 55%，其中至少四分之三高于 50%。退出运动预热后才可开启。两卡按同一批次合并证据，每过一批 β 增加 2/12，上限 2，门槛失守则下一批 β 归零。用训练数据做开关，不构成独立验证。
- 每腿前两个注意力头计算 Δu=(A_r−A)V。摆腿前半段首次具备有效证据时写入。风险差 ≤0.02、最小风险 ≥0.85 或可用轨迹少于两条都不写入。按 (0.4−φ)/(0.4−φ写入) 衰减到支撑，途中不覆盖。3.2 Hz 和 60% 支撑对应 125 ms 摆腿，50 Hz 下通常 6 或 7 个控制窗。新深度暂缺时仍保留已写信息，时钟跳变、回合重置和支撑清空。缓存不含关节指令。
- 读头与 Actor 在当前训练段可回传至写入帧。前段缓存、相位与风险值均不回传。风险预测器由并行仿真监督单独训练。β=0 时没有新增偏置，v4_ready、v4_prior_groups、v4_prior_order 和 v4_beta 应一起看。关闭偏置与只用首帧的动作 MAE 说明动作是否改变，实际减碰须看同权重闭环。

## 按需做一次同权重评估

留出一张空卡，设为 PROBE_GPU。选取 β>0 的已保存学生快照。复制一次后所有模式共用这份文件，不会让训练中的权重替换影响比较。给所有模式使用相同的私有视觉几何。

```bash
set -e
EVAL="$OUT/probe-$(date +%Y%m%d-%H%M%S)"
mkdir "$EVAL"
cp "$OUT/normal/train/student.pt" "$EVAL/fixed.pt"
mesh=()
if [[ -n "${MESH:-}" ]]; then mesh+=(--robot-mesh-dir "$MESH"); fi
for n in 24 48 80; do
  for read in normal v4-first v4-off v4-shuffle; do
    extra=()
    if [[ "$read" != normal ]]; then extra+=(--mask-k-input "$read"); fi
    CUDA_VISIBLE_DEVICES="${PROBE_GPU:?}" bash distill.sh eval "$EVAL/fixed.pt" \
      --toys "$n" --layouts 10 --num-envs 128 --eval-full-dr --eval-mix-i-dr \
      --vision-seed-mode layout --start-mode standard --seed 990101 \
      --out "$EVAL/$n-$read" "${extra[@]}" "${mesh[@]}"
  done
done
```

normal 与 v4-first 比较持续引导，v4-off 保留基础风险输入而取消新增偏置，v4-shuffle 仅打乱偏置中的有效候选代价。各密度分开比较轻碰达标、每净前进米玩具接触、重碰、峰力、跌倒、越界、到达和净速度。实际未写入、速度下降或早退都可能制造假改善。Play、评估与导出均仅运行学生控制路径。
