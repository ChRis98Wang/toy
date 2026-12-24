> 当前训练请看[按落足质量交接的蒸馏机制](STUDENT_ADAPTIVE.md)。下文保留旧版对照说明。双卡 pair 新任务采用新版训练。

# Mix E · 起摆时锁定落足计划

**问题**　同一次摆腿中，新到的深度帧或里程计噪声会不会让学生反复修改落点？E 保留 B 的网络参数量、辅助监督和混合采样，改动关节修正使用计划的时机。检验指标是同一批留出布局上的纯学生轻碰达标率、无碰撞到达率、每回合事件数和峰值力，同时检查到达率、跌倒与出界。

## 学生每 20 ms 做什么

1. FMN 从 ToF 深度、IMU、关节反馈、上一关节指令、内部相位及 UWB 航点指令生成 12 个关节的基础动作。落足预测头从记忆和本体估计每条腿从起摆到落地的水平位移，每轴限幅 ±50 cm。
2. B 每步重读预测并在摆动中段施加最大修正。E 依照 3.20 Hz、支撑相 60% 的对角小跑时钟，在首次进入摆动的控制步锁定该腿的预测。后续只用学生里程计的偏航增量反向旋转这条位移向量。位移的两端同时平移，平移量已相消。回合从支撑相开始时不会凭空生成计划。
3. E 使用 B 的关节映射器，根据当前本体和航点将锁定的位移映射到对应腿的 3 个关节。修正系数随摆动平滑升至 1，计划落地后首个 20 ms 内保持，至 80 ms 时衰减为 0。每关节最多修正 0.08 rad，合成后执行关节限幅。这里的落地时刻由时钟决定，提前碰撞不会触发改写。
4. 每个环境附加 12 个浮点数，保存四腿各自的 XY 与阶段标记。跨采样段保留，回合结束或换图清空。训练回放在微批内并行找到每条腿上一次起摆，使用当时的预测和之后的偏航变化，不额外缓存整段计划。计划和偏航补偿路径停止梯度。关节损失训练映射器，教师落足标签训练共享预测头。教师高程、精确位姿、接触与计划真值仅用于训练监督。

E 沿用 B 的摆动权重 2、动作增量 0.3、落足计划 0.01、接触概率 0.05、地形 0.02，以及碰撞前加权和足端正运动学监督。教师仍在学生控制状态上提供动作标签。

## 启动与恢复

在本分支根目录准备获准使用的私有 `assets/t1.xml` 和 Isaac Lab 3.1 Python 环境。将 `TEACHER` 指向与 B 相同的第 22408 轮、80 玩具冻结教师，比较日志中的 `teacher_sha256`。如果基线使用机器人遮挡模型，训练、恢复、评估和回放均须传入相同的 `--robot-mesh-dir`。下面用一张已空出的物理卡，先短测 26 轮验证跨布局。直接长训可移除 `--stop-after 26`。

```bash
export PY="${PY:?请指定 Lab Python 的绝对路径}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?请选择一张已空出的卡}"
OUT="runs/mix-e-$(date +%Y%m%d-%H%M%S)"
bash distill.sh legacy --variant E --teacher "${TEACHER:?请指定冻结教师}" \
  --teacher-iteration 22408 --teacher-toys 80 --profile paper \
  --num-envs 2048 --steps 128 --batch-envs 64 --seed 31517 \
  --until 50000 --out "$OUT" --stop-after 26
```

检查 `mixed_variant=E`、`plan_lock=swing_lock_v1`、`plan_locked_labels`、物理图回放、显存余量及同一进程跨布局的 `physics_ticks`。短测处于全教师控制阶段，尚无自主评估结果。保留整个输出目录，按下列命令恢复优化器、教师与混合计划。恢复时重新开回合并清空运行时记忆。

```bash
bash distill.sh resume --resume "$OUT/latest.pt" --preset trot-precision-sync \
  --fast-distill --num-envs 2048 --steps 128 --batch-envs 64 --seed 31517 --until 50000
```

在此预算下，前 63 轮由教师控制，随后 312 轮按布局减少接管。第 376 轮起接管概率为 25%，第 5001、15001、30001、42501 轮依次切换至 15%、8%、3%、0%。仅在回合重置时分配控制权。按布局从 4 至 80 玩具的九个档位抽样。随混合阶段推进，全强度物理随机域占比目标从 25% 提高至 50%、75%，强视觉扰动占比目标从 30% 提高至 50%、70%。混合难度不按成功率晋级。

## 验证落点锁定有没有帮助

- `foothold_plan_error_cm` 统计当前预测到教师标签的偏差。`plan_locked_error_cm` 统计摆动中持有的计划到同类标签的偏差，样本数见 `plan_locked_labels`。两者都不代表实际着地偏差。
- `plan_residual_abs_rad` 显示动作修正幅度，`plan_joint_mae_gain_rad` 为同状态关节误差减小量，正值表示更接近教师。与最终任务结果一起判读。
- 先固定一个存档，按同一布局分别开启和关闭整条计划修正路径。再用相同教师、种子、累计环境步和随机域的独立 B 存档复测。前者衡量 E 对修正的依赖，后者检验锁定加落地衰减的组合效果。

```bash
EVAL="$OUT/paired-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$EVAL"
cp "$OUT/student.pt" "$EVAL/fixed.pt"
for toys in 4 16 64 80; do
  for mode in on off; do
    flags=()
    if [[ "$mode" == off ]]; then flags+=(--ablate-plan); fi
    bash distill.sh resume --eval-student "$EVAL/fixed.pt" "${flags[@]}" \
      --eval-full-dr --toys "$toys" --layouts 10 --num-envs 128 \
      --seed 890001 --out "$EVAL/$toys-$mode" || break 2
  done
done
```

起摆时的错误可能会保留至落地，且锁定的是位移计划，关节映射仍会随本体和航点变化。实际落地点还受时序、滑移及执行器误差影响。上述步骤用于仿真验证，显存峰值、训练吞吐、触碰改善和实机表现均须实测。
