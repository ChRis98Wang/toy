# Toy T1 严格避障：域随机化 v1

默认 `off`。工作区主分支和旧存档不改；在此隔离 worktree 可显式试新配置。每个 profile 下地形的物理几何、FPM 高程与避障目标从同一份 seeded toy 清单生成。strict-16 的数量不变，原有课程/每 4 ms 采样接触/0.5 N 终止规则不变。

| 随机项 | pilot（训练或评估） | holdout（仅评估） | 时机 |
|---|---:|---:|---|
| 玩具尺寸等比倍率 | 0.93–1.00 | 0.85–0.92 | 每个玩具独立，布局编译时；形状、中心 XY、数量不改 |
| 连杆均匀密度倍率 | 0.97–1.03 | 1.04–1.07 | 各连杆独立，每次课程编译；质量与主惯量同步缩放 |
| 切向摩擦倍率 | 0.90–1.10 | 0.80–0.89 | 训练每环境 reset 独立抽；评估同种子所有策略与两对角共用一个样本 |

所有范围是工程小范围试点，未在真机校准。摩擦同时作用于碰撞对两侧的名义切向分量（不是把绝对 `µ=0.5–4.5` 套到 mjlab）；不改扭转/滚动摩擦。暂不随机恢复系数、动作/IMU、外力或初态，也不假冒 ToF；这条链路输入是真高程，视觉噪声再另立方案。每次阶段变更换用新 course seed，随机项用独立子流。

在本隔离目录用已有 SW Python 环境（不重装）：

```bash
PY=../t1_foothold/.venv/bin/python
"$PY" -m tools.strict eval --device cpu --toys 16 --seeds 101 102 --steps 150 \
  --dr-profile holdout --checkpoint ../t1_foothold/runs/strict-current/latest.pt
```

省略 `--dr-profile` 按原协议评估。评估每行带实际摩擦/质量/惯量回读（启用时）；同种子启动场景、参考策略、候选权重匹配，报告阶段/成功率/首碰/失败原因。GUI `play.sh` 保留名义回放，随机域对照使用上面的 strict eval。用一组种子并跑 off/pilot/holdout，不把 holdout 当训练课程。

新实验从头走 timed 入口时加 `--dr-profile pilot`，新目录保存 `dr_resolved.json`；该分支重新计算 source/runner hash，因此旧 strict-timed 权重继续训练应回原工作区（旧 PT 可用本处 eval）。新 DR checkpoint 带 profile/version，续训按同配置；标准 timed checkpoint 不保留仿真世界及其 reset 子流位置，故续训不是 bitwise 恢复。本文不建议直接替换正在运行的训练，也不启动 Colab。

## 显式落足目标约束

- Guidance/teacher 与奖励参考点必须避开该课程真实碰撞几何的 XY 投影（箱体矩形、球与圆柱圆形）；边界算占地内，仅 1 μm 容差，不加脚掌半径或大缓冲。就在边界外的点仍可选，原支持度仅影响排序。
- 没有合法候选：返回无目标（valid=false），不更新 Guidance 的落足目标；实际运行该 Guidance 的 lane 保持当前关节位置一控制步、以 `target_blocked` 结束该回合，不伪装成碰撞。仅作为蒸馏老师时屏蔽该行的老师损失。
- FPM 输出只用于地形扫描中心；它不下达落足命令，扫描仍可观察玩具。学习策略直接输出关节位置残差，没有独立 XY 目标，不做额外关节命令拦截。真实接触/碰撞仍用原 0.5 N 终止；目标合法不代表脚掌/轮胎/腿在途中一定不碰。
