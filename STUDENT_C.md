> 当前训练请看[按落足质量交接的蒸馏机制](STUDENT_ADAPTIVE.md)。下文保留旧版对照说明。双卡 pair 新任务采用新版训练。

# Mix C · 学生全程实控

C 从随机初始化开始。每个 20 ms 控制周期先让学生预测 12 个关节目标，再让冻结的 Trot Precision 教师在同一个状态给出标签。环境只执行学生动作。用本轮在线轨迹做监督更新，不保留跨轮数据集。

- 策略损失是所有有效步、12 个关节等权的目标角 MSE（rad²）。训练回传用限位前的输出，执行和 MAE 用限位后的命令。关闭摆动加权、动作增量、FK、地形、风险、落足辅助头和 PPO。里程计仍使用仿真位移单独监督，位姿用于读记忆时截断梯度。
- FMN 保留异步深度与曝光时刻补偿。输入为 ToF、IMU、关节状态、上次命令、内部相位、UWB 航点指令。真值高程和教师动作不作为学生传感器输入。
- 按时间混采 4/8/12/16/24/32/48/64/80 个玩具。同一布局内各环境玩具数量相同。前 30%、中间 30%、最后 40% 的物理全强度比例为 25/50/75%，视觉重扰动概率为 30/50/70%，保留视觉强度爬升和导航扰动。与 A/B 同种子同预算时保持布局顺序，教师实控始终为零。无升档门槛。
- 启动前使用已装好 Isaac Lab 3.1 的 Python，放好私有 assets/t1.xml。若 A/B 额外启用了机器人遮挡网格，所有命令加同样的 --robot-mesh-dir。每次新训使用新目录。pair 和 recover 仍仅用于旧 A/B。

## 单卡验证与续训

设置 PY、TEACHER 和 CUDA_VISIBLE_DEVICES 后，在 Toy 根目录执行。前 26 轮覆盖首次换图。省略 --stop-after 26 可直接按原预算训练。

```bash
export PY="${PY:?请指定 Lab 环境的 Python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?请选择一张空卡}"
OUT="runs/mix-c-$(date +%Y%m%d-%H%M%S)"
bash distill.sh legacy --variant C --teacher "${TEACHER:?请指定冻结教师}" \
  --teacher-iteration 22408 --teacher-toys 80 --num-envs 2048 --steps 128 \
  --batch-envs 64 --seed 31517 --until 10000 --out "$OUT" --stop-after 26
```

核对 metrics.jsonl 的 mixed_variant、dagger_mse、teacher_fraction、student_only.episodes、resident_mix 和 physics_ticks。教师规划图应有回放，辅助标签图为零符合预期。新学生可能频繁摔倒，先确认有效样本、关节误差、纯学生到达率及出界率。保留显存余量，24 GiB 卡可先用 1024 环境验证，续训保持相同数量。

```bash
bash distill.sh resume --resume "$OUT/latest.pt" --preset trot-precision-sync \
  --fast-distill --num-envs 2048 --steps 128 --batch-envs 64 --seed 31517 --until 10000
bash distill.sh resume --eval-student "$OUT/student.pt" --eval-full-dr --toys 80 \
  --layouts 10 --num-envs 128 --seed 890001 --out "$OUT/eval80"
bash distill.sh play --checkpoint "$OUT/student.pt"
```

对照时按相同累计环境步、固定留出种子分别评估 4、16、64、80 玩具。主指标为无碰撞到达、轻碰达标、峰力和出界。训练和评估均限仿真，不表示已通过实机验证。
