# E / F 多时域 Risk 迁移训练

在对应的 Toy 分支工作目录使用已配置的 Isaac Lab Python 和私有 assets/t1.xml。E 保留摆动计划锁定修正，F 不增加该修正。两者都可以从同一个 H 或 H-Warmup 完整存档初始化，或分别从原有同名的 adaptive_v2 存档迁移。M 的主干不同，不能用于此入口。

## 启动

先固定一份源 latest.pt 及其同目录的 frozen_teacher.pt，避免两次启动间源存档滚动更新。设置 SRC 为这份固定的完整学生存档路径。源训练使用过机器人网格时，还要设置 MESH 为原目录。两组使用相同种子和同一教师。原目录不变。

```bash
# F 工作目录用 GPU=3，E 工作目录用 GPU=4
: "${SRC:?请设置固定的完整学生存档路径}" "${GPU:?请设置 GPU 编号}"
OUT="runs/risk-wide-gpu${GPU}-$(date +%Y%m%d-%H%M%S)"
opts=()
if [[ -n "${MESH:-}" ]]; then opts+=(--robot-mesh-dir "$MESH"); fi
CUDA_VISIBLE_DEVICES="$GPU" bash distill.sh risk-wide "$SRC" --out "$OUT" \
  --teacher-iteration 22408 --teacher-toys 80 --num-envs 2048 --steps 128 \
  --batch-envs 64 --seed 31517 --until 50000 "${opts[@]}"
```

显存紧张时先把 batch-envs 设为 32。可在首次启动时加 --stop-after 100 验证换图、采集和更新。后续使用下面的命令恢复新任务。

```bash
CUDA_VISIBLE_DEVICES="$GPU" bash distill.sh resume --resume "$OUT/latest.pt" \
  --preset trot-precision-sync --fast-distill --num-envs 2048 --steps 128 \
  --batch-envs 64 --seed 31517 "${opts[@]}"
```

迁移继承学生网络、同一教师和相机约束。H 的条件落足解码器保留，E 从 H 的辅助头恢复计划预测。新增修正层零输出初始化。优化器、课程、轮次和在线缓存重新开始。沿用 E/F 的按玩具数独立交接，默认前 3 个布局共 75 轮全示范，此时没有学生风险标签。常规全物理随机占比 75%，强视觉占比 70%，V25 从满强度开始，考核两者均为 100%。普通 resume 保留原存档定义，不会替换旧网络。

## 判断是否有效

四腿独立预测从本次动作后开始的 2、4、6、10 个控制步内接触和重碰的概率。重碰要求峰力严格大于 60 N，接触要求大于 0.5 N。每个时间窗独立排除教师控制、无效量测和缺失尾部，终止动作计入，重置后不串标签。保留 120 ms 原损失和接口，另外三个窗口的平均 BCE 权重为 0.01。概率随时间窗单调不减。多时域重碰概率调节新增关节修正，单关节总 Risk 修正限制在 ±0.05 rad。训练真值不进入学生观测。预测针对当前拟执行动作，未给未执行的候选点打动态碰撞标签。

metrics.jsonl 保留 future_hard_rate 等 120 ms 数据，并增加 future_40ms_hard_brier、future_80ms_hard_brier、future_200ms_hard_brier 及各窗口样本数。部署接口 window_probabilities() 返回四个时域、四条腿、接触和重碰两项，旧 risk_probabilities() 始终返回 120 ms。

```bash
for toys in 12 24 80; do
  CUDA_VISIBLE_DEVICES="$GPU" bash distill.sh eval "$OUT/student.pt" --eval-full-dr \
    --num-envs 128 --layouts 5 --seed 890001 --toys "$toys" \
    --out "$OUT/eval-${toys}-$(date +%s)" "${opts[@]}"
done
```

各布局 hard_warning 在连续四步无接触后首次直接重碰时，检查提前四个控制步发出的 120 和 200 ms 概率是否达到 10%。报告分腿召回及无重碰窗口误报率。无样本时结果为空。它只衡量直接重碰，不覆盖先轻碰再加力。对照同布局下的纯学生轻碰达标率、事件数、峰力和到达率，同时参考 forecast_40ms 到 forecast_200ms 的校准数据。

## 自主采样和后轮扫掠

新迁移使用 risk-wide 或 risk-field。原有 E/F 多时域学生也可从同名分支的 latest.pt 迁移。旧任务直接 resume 会沿用原接管表。默认先示范 3 个布局，每布局 25 轮。之后 9 档独立交接，按整回合抽取教师，概率依次为 40%、20%、5%、0%。失败时最多增加 10 个百分点，布局与重置补示范不叠加。零接管阶段不插入示范。全强度考核、落地核验和随机域下限保持原样。

建议先用同一 H 存档在三份独立工作目录启动，GPU 3 跑 F 的 risk-wide 作对照，GPU 4 跑 E 的 risk-field，GPU 7 跑 F 的 risk-field。E 还有摆腿计划修正。两条 Field 先用 1024 环境、32 环境微批，实测显存再调整。对比 Field 的效果应让 F 两组使用相同批量、相同种子和相等采样量。

```bash
: "${SRC:?请指定固定的完整学生存档}" "${GPU:?请指定卡号}"
mode=risk-field
if [[ "$GPU" == 3 ]]; then mode=risk-wide; fi
OUT="runs/${mode}-gpu${GPU}-$(date +%Y%m%d-%H%M%S)"
opts=()
if [[ -n "${MESH:-}" ]]; then opts+=(--robot-mesh-dir "$MESH"); fi
CUDA_VISIBLE_DEVICES="$GPU" bash distill.sh "$mode" "$SRC" --out "$OUT" \
  --teacher-iteration 22408 --teacher-toys 80 --num-envs 1024 --steps 128 \
  --batch-envs 32 --seed 31517 --until 50000 "${opts[@]}"
```

Risk Field 由学生 ToF、IMU 和自身里程计对齐，结合 FMN 特征。仅用训练场景的距离场生成监督，每次换图同步更新。未来模式对每腿 49 个候选扣除 1.5 倍空间风险，保留原有可见性、禁落和起摆锁定。前足检查落地邻域。后轮从关节反馈推算轮心，沿轮心到候选点的地面投影等距取 21 点，检查 5×3 格轮廓，按路径最大值 65% 和平均值 35% 合成风险。未观测位置先验 0.5。这是二维近似，未模拟轮子离地高度和真实弧线。采集和回放共用 uint8 评分。空间风险分数和动态重碰概率各自监督。

预警以学生实际发出的 120 和 200 ms 预测分别计数。当前腿连续 4 步无接触后，第 5 步超过 60 N 记为突发重碰。提前 80 ms 概率达到 10% 记为命中。无重碰的有效预测窗口中报警的比例为误报率。排除教师、跨回合和无效样本。分母为零时不报比率。监控字段使用 warn80_120 和 warn80_200 前缀。

完成 9 档自主复核产生 ppo-ready.pt 后，以下命令会先运行独立全强度验证。通过后以零教师实控进行 PPO，教师仅提供模仿标签。原有事件、严重度增量、接触时长代价继续生效，任意腿实测玩具峰力超过 60 N 的每个控制步额外扣 0.10，同步多腿不重复计费。旧 PPO 直接恢复保持旧奖励。

```bash
CUDA_VISIBLE_DEVICES="$GPU" bash distill.sh finetune "$OUT/ppo-ready.pt" \
  --out "$OUT-ppo" --num-envs 1024 --steps 128 --batch-envs 32 "${opts[@]}"
```
