# T1 · V5 四足玩具碰撞排序

[中断恢复与 KL 检查](docs/T1_KL_Recovery.html) · 从完整存档续训使用 `python tools/resume_k_trajectory.py --help`。下方新建命令保留原行为。

[网络与梯度图](docs/T1_V5_Foot_Rank.html) · [V4 基线](K_V4.md)

从 V4 的 compact 学生结构开始，保留主 ToF 光轴深度 288×190、机体反馈、航点、视觉与落足记忆、摆腿引导缓存。学生以 50 Hz 直接输出十二个关节目标。足端力、地面反力、玩具真值和并行试验都是仿真端数据。无需给学生或导出图提供足底传感器。

## 本地单卡

在已有 Toy 训练环境中，用单独工作区保留现有训练。准备原来验证过的私有简化模型 `assets/t1.xml` 和 96 玩具 Trot Precision 的 Teacher V2 #5000 权重。若原训练使用私有视觉网格，沿用其 MESH 绝对目录。PY 可指向原 Python 解释器。

```bash
unset GPUS
export GPU=0 ENVS=1024 ITERS=50000
export TEACHER=/absolute/path/teacher-v2-5000.pt
export OUT="$PWD/runs/k-v5-$(date +%Y%m%d-%H%M%S)"
bash tools/train_k_v5.sh --plan && bash tools/train_k_v5.sh --run
```

仅 --run 检查空闲卡并后台启动。若显存紧张，可用 ENVS=512 配合新 OUT 重新启动。每卡每轮 128 步，学生从零训练，无自动中途评估断点。若将来需要同步训练一个模型，可改用 `unset GPU` 和 `export GPUS=0,1`。不额外套 torchrun。

```bash
tail -n 20 "$OUT/normal/train.log"
python3 tools/k_training_check.py "$OUT/normal/train" --last 100
```

在首份日志核对 `v5_foot_rank=foot_toy_200ms_v1`、`risk_grad_mode=isolated`、`profile=compact`。沿用 deploy 物理随机域、ToF V25、起点前方方阵和 K-Motion 课程。教师仅在训练时示范和标注。教师 V2 来自 mixed-v2，学生布局仍用 rich。

## 什么发生了变化

- 落足图在首次承重时标注底面是否踩玩具。轨迹头的第一通道改为 200 ms 内 FOOT 几何接触玩具超过 0.5 N，覆盖轮胎侧擦。为兼容历史统计，原始日志中这个动态通道仍用 traj_sole 前缀。另两项为同腿任一部件碰玩具、同腿玩具接触峰力超过 60 N，含轴壳。普通地面只帮助确定承重。
- 从确定性学生采样，按四足分层。每个入选起点只改变一条腿，测 5 个位置 × 2 个摆腿高度，同时记录所有腿。两条原始轨迹用于核验。仅在同一起点同一腿内排序。若另一条腿新增足底、足端、整腿碰撞或重碰，或目标腿新增重碰，舍弃该方向的配对。单条轨迹上已知的标签仍训练 BCE。
- 按事件分别对有效足等权平均排序，足端、整腿、重碰的排序权重为 3、1、2。BCE 仍等权。风险监督只训练隔离的预测模块。风险概率以截断梯度的方式送给动作侧。Actor 的综合风险权重沿用 1、1、2，额外偏置须经 12 个布局的历史门槛和每足独立检查。
- 核对 100 轮确定性学生的逐足接触步占比、有效排序对及其正确率、否决数、最新门控和动作回放。独立评估报告每足发生过接触或重碰的回合比例，分母不同。动作变化不能证明减少碰撞。
- 独立 RL 的 learn 模式重新积累四足门控，verify 只验留出布局并使用同一配对过滤。Play、独立评估和导出读取存档 β，不调用教师或物理分叉。

## 同权重评估与导出

在单卡训练结束或另有空闲卡时使用。将 PROBE_GPU 指向空闲卡。使用统一私有视觉网格与初始条件。

```bash
set -e
EVAL="$OUT/probe-$(date +%Y%m%d-%H%M%S)"
mkdir "$EVAL"
cp "$OUT/normal/train/student.pt" "$EVAL/fixed.pt"
mesh=()
if [[ -n "${MESH:-}" ]]; then mesh+=(--robot-mesh-dir "$MESH"); fi
for n in 24 48 80; do
  for read in normal v5-foot v4-off; do
    extra=()
    if [[ "$read" != normal ]]; then extra+=(--mask-k-input "$read"); fi
    CUDA_VISIBLE_DEVICES="${PROBE_GPU:?}" bash distill.sh eval "$EVAL/fixed.pt" \
      --toys "$n" --layouts 10 --num-envs 128 --eval-full-dr --eval-mix-i-dr \
      --vision-seed-mode layout --start-mode standard --seed 990101 \
      --out "$EVAL/$n-$read" "${extra[@]}" "${mesh[@]}"
  done
done
bash distill.sh export-onnx "$EVAL/fixed.pt" --out "$EVAL/onnx"
```

v5-foot 将可见候选的动态足端概率置中，保留整腿、重碰和空间特征。v4-off 只关额外偏置。各档分别比较每米碰撞、四足接触率、轻碰达标率、到达率、速度和跌倒率。默认导出使用共享 weights.bin，需随 fresh.onnx、hold.onnx 和 manifest.json 一并交付。模型大小、板端 20 ms 时限和闭环效果需分别验证。
