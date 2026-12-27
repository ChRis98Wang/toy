# Toy 学生联合训练 · Mix I

**K 学生首次重碰预警**　[旧存档续训、六卡启动和效果验证](K_WARNING.md) · [逐组技术说明](docs/K_Early_Warning.html)

**渐退蒸馏与自主落足**　[六卡启动和恢复](FADE_SIX.md) · [逐个实验的技术报告](Toy_Fade_Technical_Report.html)

4 号 Single-Lock 和 7 号 I-Anchored 使用新目标，3 号与 6 号保留各自的原目标。默认入口仍按原协议运行。

已完成 E、I 第 1,800 轮评估的实验请参考[六卡地图对照、续训至 50,000 轮与实验记录](MIX_I_TIMELINE.md)。

新版 Risk Field 采用锚定历史地图。旧存档默认保留原行为。见[同权重三组对照与独立续训](RISK_MAP_EVAL.md)。

多组对比请使用[七组短测和续训指令](MIX_I_TRIALS.md)。新迁移使用 impact_v3，重碰计入机身，后轮附加代价只看轮子。评估分别记录后腿与后轮重碰的回合数，旧 impact_v2 续训保留原奖励。

## 迁移与续训

已训练的同步 Trot 学生可用 `mix-i` 开一个独立实验。保留原目录及其 `latest.pt`。新实验复用策略参数、机器人和冻结教师，重新初始化优化器和调度。原命令及旧存档的 `resume` 延续原机制。每个 GPU 使用不同的 OUT。

- E、F、F Risk Field、I 分支可从各自的自适应 E/F 或标准 H 开始，使用 49 点评分、扫掠风险和多时域预测。E 保留额外的摆腿计划头。H 转 E 需要带辅助头的完整存档。
- H、H Warmup 和 Memory M 使用各自的条件动作头与原有风险头，作为同一训练机制的对照。M 权重使用 M 分支。H Warmup 已经预热过的模型不重复预热。
- 保持原 Isaac Lab 环境及私有模型配置。SRC 指向原训练目录的 latest.pt，同目录应有 frozen_teacher.pt。如果单独存放，请另传 --teacher。保留原实验的 --robot-mesh-dir 参数（如有）。程序核验教师和机器人摘要。

```bash
: "${SRC:?请设置原学生 latest.pt 的绝对路径}"
export OUT="runs/mix-i-$(date +%Y%m%d-%H%M%S)"
bash distill.sh mix-i "$SRC" --out "$OUT" --teacher-iteration 22408 --teacher-toys 80 \
    --num-envs 1024 --steps 128 --batch-envs 32 --seed 31517 --until 50000 --stop-after 100
```

短测跨过三个布局切换，结束后检查数值、显存余量和实测采样比例。保持同一 OUT，在相同环境继续训练。

```bash
bash distill.sh resume --resume "$OUT/latest.pt" --preset trot-precision-sync \
    --fast-distill --num-envs 1024 --steps 128 --batch-envs 32 --seed 31517 --until 50000
```

## 谁执行，谁学习

每个布局随机划分互斥环境，整回合保持执行者。每 25 轮在同一仿真进程中换布局，清空记忆。每 12 张布局覆盖 4、8、12、16、24、32、48、64、80 各一次，另外三张向当前练习难度倾斜。首张 16。跨阶段时先完成这一组的排布。默认 50000 轮、每轮 128 步时使用下表。短预算会相应缩短教师参与期。

|轮次|教师示范|确定性学生|探索学生|
|---|---:|---:|---:|
|1–500|30%|50%|20%|
|501–1500|10%|50%|40%|
|1501 起|0%|40%|60%|

- 教师全程给三组当前状态打动作标签。所有有效样本用于关节、动作变化、足端轨迹与空间监督。两组学生的实际接触用于风险学习。碰撞前的额外模仿权重加倍。
- 仅探索学生参与 PPO。起摆时只在观测支持的候选上抽样，保存选点、有效掩码及实际锁定状态。重放使用同一选点。联合对数概率为有效起摆腿类别与 12 维高斯的对数概率之和。无支持时不产生类别梯度。部署始终选最高分。
- PPO 使用执行后的进度、终止和碰撞。除原回报，每个超过 60 N 的控制步扣 0.10，超出部分按 120 N 归一化后乘 0.05，上限 0.10。后轮接触及重碰分别加扣 0.04 和 0.06。每腿首次有效触地偏差以 5 cm 归一化后乘 0.04，上限 0.08。PPO 不直接修改空间风险标签。默认学习率 1e-5、归一化动作标准差 0.02、最多两轮更新。
- metrics.jsonl 的 mix_i_greedy_* 用于确定性学生，mix_i_ppo_* 用于探索学生。teacher_fraction 表示实控比例。比较时固定种子、玩具数和随机域。调度退出不代表通过能力测试。

## 传感与随机域

保留原 V25 的 288×190 光轴深度、112°×82°、0.25–6 m、10 Hz、40–120 ms 基础延迟以及抖动、低反射、缺失、冻结和 UWB 包延迟。普通布局全物理和强视觉的目标占比分别为 75% 和 70%，每隔一组 12 图切换到 100% 和 100%。各档从头开启完整强度。

强视觉回合平移误差每轴 ±10 mm，俯角 3°–11.5°。其中随机 25% 在原始深度上叠加每回合固定的 ±20 mm 偏置、距离二次噪声、阈值 8 cm 的边缘缺测和时序相关空洞。为适配实际视场，噪声多项式的自变量限于 2 m，原始量程保持 6 m。边缘在加白噪声前计算。局部重置仅更新相应环境。检查 dr_tof_stress_share、dr_tof_mount_mm_max、dr_tof_pitch_deg_min/max 和 dr_tof_age_ms_mean。

保留摩擦 0.1–4.5、原推力脉冲、长延迟及增益随机化。基座附加载荷 −0.5 到 3 kg，基座质心每轴 ±5 cm，电机倍率 0.8–1.2。执行延迟补充 4 ms，保留最长 20 ms。原反馈旁路中加入 IMU 与编码器独立 2–8 ms 延迟，在 4 ms 物理采样之间插值。观察 dr_imu_ms_mean 和 dr_encoder_ms_mean。附加的陀螺、重力、关节角与角速度噪声随物理强度缩放。随机域是工程假设，需要真机数据校准。

## 上机接口与验收

```bash
bash distill.sh check-deploy "$OUT/student.pt" --device cpu --ticks 250
for n in 4 16 24 48 64 80; do
    bash distill.sh eval "$OUT/student.pt" --eval-full-dr --toys "$n" --layouts 10 \
        --num-envs 128 --seed 890001 --out "$OUT/eval-$n" || exit 1
done
```

在学习停止或使用固定副本时评估。JointController.step 只接收时间戳、光轴深度（米）、机身陀螺与单位重力、12 个关节角和角速度、UWB 航点指令（机身水平系 x、y、航向误差正余弦和剩余秒数）。相位、上次输出和记忆在内部更新。输出为 gait.MOTORS 顺序的 12 个绝对关节目标（弧度）。教师、地形高程和接触真值不传入控制器。

check-deploy 只运行离线合成输入，检查重置、缺帧超时、限位和 20 ms 计算预算。还需在目标机上用录制的传感器流核对轴向、时钟、航向、关节顺序、控制时延及失联保护。单独检查同场纯学生的事件数、轻碰率、后轮重碰和跌倒。通过硬件在环及保护架低速测试后再决定是否落地。

## 核对学生实际控制

用冻结的学生权重分别回放和评估。以下命令针对 Mix I 随机域，使用训练时相同的机器人资源。原存档启用了机身遮挡时，两条命令都需追加 `--robot-mesh-dir "$MESH"`。

```bash
bash distill.sh play --checkpoint "$OUT/student.pt" --full-dr --toys 80 --seed 990001
bash distill.sh eval "$OUT/student.pt" --eval-full-dr --eval-mix-i-dr --toys 80 \
  --layouts 10 --seed 990001 --num-envs 128 --out "$OUT/verify-80-$(date +%Y%m%d-%H%M%S)"
```

- 学生回放请用 `distill.sh play`。`play.sh` 属于旧的教师工具。普通学生回放沿用保存的随机域配置，`--full-dr` 要求全强度物理和 V25 强视觉。相同种子下单环境回放和批量评估可能采到不同扰动。
- Play 和 Eval 均只允许学生网络输出控制指令。每步在执行器延迟队列入口对照学生动作经固定比例、零位和关节限位解码后的 12 个关节角。教师混入、非有限值、动作被替换、重复或漏发均中止。延迟、执行器响应和物理扰动保留。真值只用于传感器仿真、环境终止和诊断，不参与动作修正。
- 检查回放的每条 JSON 和 `evaluation.json` 各布局的 `control_audit`。要求 `teacher_commands=0`，`student_commands=control_ticks × 环境数`。`clipped_joints` 计被限幅的关节次数。批量指令数覆盖整批执行的控制步，成绩只取每个环境首次穿越。手动重置、关闭和截断均不算成功。
- 原生权重验收用 `policy_mode=checkpoint`。改变地图、记忆读法或候选评分的消融以配置和 `policy_overrides` 区分。历史结果缺少逐步核验字段时需单独标明，不能补填为已验证。
