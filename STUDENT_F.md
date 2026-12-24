> 当前训练请看[按落足质量交接的蒸馏机制](STUDENT_ADAPTIVE.md)。下文保留旧版对照说明。双卡 pair 新任务采用新版训练。

# Mix F · 四腿碰撞概率与关节修正

**目标**　检验在 [D 的 ToF 空间记忆](STUDENT_D.md) 上增加短时接触预测，能否在维持到达率的同时减少踩玩具和重碰。F 沿用 D 的全程学生实控和等权关节角 MSE，教师第 22408 轮只提供同状态动作标签。这里测试的是概率监督与关节修正的合并效果。

## 每 20 ms 的动作和概率

1. 先用 FMN 时序特征、本体、航点和 D 读出的稀疏点生成 12 维候选动作。外部观测仍为 10 Hz ToF 深度、IMU、关节和 UWB 航点。保留内部相位、历史命令、里程计和原有随机域。不读取教师计划、高程图、碰撞标签、真实位姿或仿真参数。
2. 预测头读 FMN 记忆、本体和航点共 49 维、带时间的 32 个空间点共 128 维、停止梯度的候选动作 12 维。96 维 ELU 隐层输出四组 logits。对每条腿，p 是接触概率，q 是给定接触后重碰的条件概率。实际输出为 p 和 p×q，两者均在 0 至 1 之间，重碰概率不超过接触概率。
3. 独立的 64 维 ELU 隐层为每条腿生成两组关节修正方向。经 tanh 限幅，分别乘以 p×(1−q) 和 p×q，相加后乘 0.05 rad。该支路初始输出为零，单关节最大修正 0.05 rad，在 D 原动作上叠加后再应用关节限位。航点和速度课程不变。关节损失训练修正映射，经过概率门时停止梯度。概率头通过自身监督更新，并与 FMN 共享特征。
4. 这里预测当前策略将实际遇到的接触。它没有模拟多个候选动作的反事实后果。预测的可靠程度和修正的控制收益需要分开验证。

## 标签、损失与监控

- 训练用每个 20 ms 控制步中的全部 5 个物理子步。取每条腿与玩具之间的最大单点力，含足、后轮和腿段，排除地面与机身。顺序为 FL、FR、RL、RR。
- 从发出动作 t 之前预测其执行区间到 t+5 共 6 个控制步，最长 120 ms。峰力大于 0.5 N 标接触，大于 60 N 标重碰。持续接触也计入。到终止步即停止，不能跨重置。未结束回合在采样段尾缺少未来帧的时刻不算损失。无效样本也屏蔽。
- 风险损失为接触 BCE 加仅在接触时计算的条件重碰 BCE，对有效腿时刻求均值，再乘 0.01。总损失另含 D 的关节 MSE 与里程计损失。训练日志的 risk_weight=0 对应旧单步辅助项。检查 future_risk_weight、future_risk_steps、future_risk_samples 和 future_risk_loss。
- future_contact_rate、future_contact_pred、future_contact_brier 看接触，future_hard_* 看重碰。rate 和 pred 的 _FL 等后缀为分腿统计。总体按有效腿时刻平均，与任一腿接触的概率、按回合去重事件数采用不同口径。risk_correction_abs_rad 是修正绝对值均值。
- 混合训练每个布局抽一次难度，范围为 4 至 80 个玩具。成功率不控制升档。全强度物理随机域占比目标依次为 25%、50%、75%，强视觉随机域为 30%、50%、70%。同步对照时须统一训练总轮数、环境数、采样长度、种子、轮次和机器人遮挡选项。不同阶段的随机域覆盖有差异。

## 从零启动

在这个分支的根目录准备私有 assets/t1.xml、Isaac Lab 3.1 环境和与 D 相同的冻结教师。若对照使用机器人遮挡，所有命令都加相同的 --robot-mesh-dir。下面保留 50000 轮混合计划，先检查 26 轮能跨一次换场。直接长训可去掉 --stop-after 26。若原 D 采用不同总轮数，应和 D 统一。

```bash
export PY="${PY:?请指定 Lab Python 的绝对路径}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?请选择一张空卡}"
OUT="runs/mix-f-$(date +%Y%m%d-%H%M%S)"
bash distill.sh legacy --variant F --teacher "${TEACHER:?请指定冻结教师}" \
  --teacher-iteration 22408 --teacher-toys 80 --profile paper \
  --num-envs 2048 --steps 128 --batch-envs 64 --seed 31517 \
  --until 50000 --out "$OUT" --stop-after 26
```

检查同一 PID 和持续增长的 physics_ticks、物理图回放、显存余量、teacher_fraction 为零、有效预测样本数大于零。短测后接续原目录。

```bash
bash distill.sh resume --resume "$OUT/latest.pt" --preset trot-precision-sync \
  --fast-distill --num-envs 2048 --steps 128 --batch-envs 64 --seed 31517 --until 50000
```

## 分离预警能力与控制收益

冻结同一学生存档，使用相同的全强度随机域和留出种子，分别开启与关闭 F 的修正。D 的空间记忆及 FMN 保持工作。另将相同训练预算的 D 在相同布局评估，检验整体收益。先测 12 和 64 玩具，再复测 4、16、80。按布局配对比较纯学生轻碰达标率、无碰撞到达率、每回合事件数和峰值力，同时检查到达率、摔倒和出界。

```bash
EVAL="$OUT/paired-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$EVAL"
cp "$OUT/student.pt" "$EVAL/fixed.pt" || exit 1
for n in 12 64; do
  for mode in on off; do
    opts=()
    if [[ $mode == off ]]; then opts+=(--ablate-risk); fi
    bash distill.sh resume --eval-student "$EVAL/fixed.pt" --eval-full-dr "${opts[@]}" \
      --toys "$n" --layouts 10 --num-envs 128 --seed 890001 --out "$EVAL/$n-$mode" || exit 1
  done
done
```

evaluation.json 的每个布局含 forecast_120ms。all 统计首回合的有效腿时刻，previously_clear 仅取上一控制步该腿未接触玩具的时刻，排除回合首步。分别报告接触和重碰的预测均值、实际频率、Brier、同分布常数预测的 Brier 及十分箱校准。检查未接触子集的 Brier 能否低于 constant_brier，再看各概率箱的实测频率。若预测准确而关闭修正也不影响轻碰率，优先检查关节修正而非继续加大预测权重。

## 回放

```bash
bash distill.sh play --checkpoint "$OUT/student.pt" --camera top --toys 64
bash distill.sh play --checkpoint "$OUT/student.pt" --headless --toys 64 --dump-tof "$OUT/foot-risk.npz"
```

ToF 面板显示各腿接触和重碰概率。NPZ 的 future_prob 形状为 [时间步,4,2]，与做出动作时的观测对齐。推理接口 JointController.step 保留 12 维关节指令，执行后可读 risk_probabilities()。这组概率和修正尚需仿真与标定验证，不能当作实机保护机制。
