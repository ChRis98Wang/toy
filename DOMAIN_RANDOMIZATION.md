# Toy T1 严格避障域随机化

默认 `off`。用 `--dr-profile dynamics` 开启逐回合动力学随机化。训练和评估保持同一套对角步态时钟、足端扫描和接触终止规则。玩具接触点合力严格大于 0.5 N 时记录首个超限子步，在该控制周期末终止。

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

每次只重采样需要重置的环境，始终以编译时的名义模型为基准。mjlab 负责重新计算质量和惯量相关常数。评估按种子为各策略与两种对角相位提供相同的扰动。提前终止可能发生在脉冲开始之前。小于 50 ms 的短评估从第一个子步开始施加，按实际时长截断。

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

训练生成的 `dr_resolved.json` 按阶段记录初次重置后前四个环境的实际参数，包含原始地面回弹目标和求解器的 `solref`。评估 JSONL 各行带有相应的 `domain`。回放共用配对评估的抽样规则。GUI 支持 `off` 和 `dynamics`。同一组权重可跨配置评估。

计时课程 `tools.strict_timed` 和 Colab 管理器 `tools.long_job --strict` 同样接受 `--dr-profile dynamics`。快照携带随机化记录。续训要求相同配置及版本，计时课程还检查源码、预算、终止阈值。恢复时会重新建立并行环境，仿真状态和随机流位置不会逐位恢复。

## pilot 与 holdout 版本 1

| 随机项 | pilot（训练或评估） | holdout（仅评估） | 时机 |
|---|---:|---:|---|
| 玩具尺寸等比倍率 | 0.93～1.00 | 0.85～0.92 | 每个玩具独立，布局编译时，形状、中心 XY、数量不变 |
| 连杆均匀密度倍率 | 0.97～1.03 | 1.04～1.07 | 各连杆独立，每次课程编译，质量和主惯量同步缩放 |
| 切向摩擦倍率 | 0.90～1.10 | 0.80～0.89 | 训练按环境重置独立抽样，评估时同一场景共用一个样本 |

这两个配置同时缩放碰撞双方的切向摩擦，保持原有子种子。所有配置下，物理几何、FPM 高程和避障目标使用同一份玩具清单。

## 显式落足目标约束

- Guidance/teacher 与奖励参考点必须避开该课程真实碰撞几何的 XY 投影（箱体矩形、球与圆柱圆形）；边界算占地内，仅 1 μm 容差，不加脚掌半径或大缓冲。就在边界外的点仍可选，原支持度仅影响排序。
- 没有合法候选：返回无目标（valid=false），不更新 Guidance 的落足目标；实际运行该 Guidance 的 lane 保持当前关节位置一控制步、以 `target_blocked` 结束该回合，不伪装成碰撞。仅作为蒸馏老师时屏蔽该行的老师损失。
- FPM 输出只用于地形扫描中心；它不下达落足命令，扫描仍可观察玩具。学习策略直接输出关节位置残差，没有独立 XY 目标，不做额外关节命令拦截。真实接触/碰撞仍用原 0.5 N 终止；目标合法不代表脚掌/轮胎/腿在途中一定不碰。
