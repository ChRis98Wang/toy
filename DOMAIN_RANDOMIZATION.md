# Toy T1 严格避障域随机化

`tools/contact_course.sh` 默认使用 [`deploy` 随机域](DEPLOY_DR.md) 和 `fan` 航点。可单独设置 `DR_PROFILE=off` 或 `WAYPOINT_MODE=straight` 做对照。直接调用 Python 训练入口时，随机域默认 `off`。旧版 `--dr-profile dynamics` 仍可用。本分支使用 `cat-smooth` 步态的 `direct_joint_v1` 存档。训练与评估均使用五维 waypoint、相位观测和 FPM 扫描。严格模式下，玩具接触点合力严格大于 0.5 N 时记录首个超限子步，在该控制周期末终止。

## dynamics 版本 2

此配置把 T1 Newton 参考方案的扰动映射到 mjlab 和 MuJoCo Warp。保持给定种子的名义玩具几何，单独考察动力学。所有范围均为仿真实验设置，尚未用实机标定。

| 变量 | 采样范围 | 生效方式 |
| --- | --- | --- |
| 连杆质量、主惯量 | 名义值的 0.9～1.1 倍 | 17 个刚体各自抽取质量和惯量两个独立倍率。每个刚体的三个主惯量共用其惯量倍率 |
| 质心 | 各轴 ±3 mm | 在连杆局部坐标系内平移 |
| 腿部 Kp、Kd | 名义值的 0.8～1.2 倍 | 12 个关节分别采样，Kp 为 64～96，Kd 为 3.2～4.8。两后轮无执行器，被动阻尼固定为 0.5 |
| 地面切向摩擦 | 绝对值 0.5～4.5 | 提高地面接触优先级，低摩擦样本也能生效。玩具材料不变 |
| 地面回弹目标 e | 0～0.5 | 用线性碰撞模型近似换算为接触阻尼比。保留原时间常数 |
| 机身外力及力矩 | 各轴 ±1 N，力矩各轴分别为 ±12.5、±3、±3 N·m | 每回合随机安排一次 50 ms 脉冲，按当前机身朝向转到世界系。在 4 ms 物理步长下施加 12 个整步和 1 个半幅步 |

每次只重采样需要重置的环境，始终以编译时的名义模型为基准。mjlab 负责重新计算质量和惯量相关常数。评估按种子为各策略与两个起始相位（0 和 0.5）提供相同的扰动。提前终止可能发生在脉冲开始之前。小于 50 ms 的短评估从第一个子步开始施加，按实际时长截断。

对于正的 e，使用 `ζ = -ln(e) / sqrt(π² + ln²(e))`，e 为零时取临界阻尼。MuJoCo 的软接触还受时间步长、形状和负载影响，不能把输入目标值当成实测反弹系数。详见 [MuJoCo 求解参数](https://mujoco.readthedocs.io/en/3.8.0/modeling.html#solver-parameters)及[接触混合规则](https://mujoco.readthedocs.io/en/3.8.0/modeling.html#contact-parameters)。

## 本地复现

先准备 `assets/t1.xml` 并执行 `bash install.sh cpu`。以下命令新建输出目录，从头做一次 CPU 流程检查，再按相同种子和步数评估及回放。

```bash
OUT="runs/dynamics-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m tools.strict train --device cpu --toys 16 --limit-n 0.5 \
  --dr-profile dynamics --num-envs 4 --rollout 8 --iters 1 --out "$OUT"
.venv/bin/python -m tools.strict eval --device cpu --toys 16 --seeds 101 --steps 900 \
  --dr-profile dynamics --checkpoint "$OUT/latest.pt" --output "$OUT/eval.jsonl"
./play.sh --checkpoint "$OUT/latest.pt" --toys 16 --seed 101 --steps 900 \
  --phase 0.0 --dr-profile dynamics --once
```

训练生成的 `dr_resolved.json` 按阶段记录初次重置后前四个环境的实际参数，包含原始地面回弹目标和求解器的 `solref`。评估 JSONL 各行带有相应的 `domain`。回放共用配对评估的抽样规则。GUI 支持 `off`、`dynamics` 和 `deploy`。同一组权重可跨配置评估。

计时课程 `tools.strict_timed` 和 Colab 管理器 `tools.long_job --strict` 同样接受 `--dr-profile dynamics`。快照携带随机化记录。续训要求相同配置及版本，计时课程还检查源码、预算、终止阈值。恢复时会重新建立并行环境，仿真状态和随机流位置不会逐位恢复。

## pilot 与 holdout 版本 1

| 随机项 | pilot（训练或评估） | holdout（仅评估） | 时机 |
|---|---:|---:|---|
| 玩具尺寸等比倍率 | 0.93～1.00 | 0.85～0.92 | 每个玩具独立，布局编译时，形状、中心 XY、数量不变 |
| 连杆均匀密度倍率 | 0.97～1.03 | 1.04～1.07 | 各连杆独立，每次课程编译，质量和主惯量同步缩放 |
| 切向摩擦倍率 | 0.90～1.10 | 0.80～0.89 | 训练按环境重置独立抽样，评估时同一场景共用一个样本 |

这两个配置同时缩放碰撞双方的切向摩擦，保持原有子种子。所有配置下，物理几何、FPM 高程和避障目标使用同一份玩具清单。

## 训练与诊断中的落足目标

- 按随机化后的尺寸检查箱体矩形、球与圆柱圆形的水平投影。前脚用半径 22 mm 的圆盘，后轮用与机身航向一致的 140 × 30 mm 矩形。各增加 2 mm 余量，边界接触算不合法，另留 1 μm 数值容差。规划器还排除预测落地位姿下的 IK 无解候选，再按支撑度等条件选点。
- FPM 预测点决定局部高程扫描中心。几何目标只供奖励、Critic 和诊断使用。策略不读取目标、IK 或有效性标志。几何无解时仍执行策略动作，只有显式 `--guidance` 的引导对照可能因此以 `target_blocked` 结束。
- 选点检查只约束落地几何。摆腿、小腿和机身仍可能擦碰，接触统计依据物理求解器。仿真扰动引起的落地偏差请用实测触地事件评估。
