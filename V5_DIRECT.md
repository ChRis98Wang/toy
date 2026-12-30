# V5-Direct

单机 1 / 2 / 4 / 8 卡使用 [README](README.md) 和 [安装与验收](AGENT_HANDOFF.md)。以下 [ops](ops/README.md) 是原有单卡工作流。所有资产使用本地只读链接，不随代码发布。

```bash
bash ops/run.sh plan
bash ops/play.sh --check
```

原单卡工作区由 Dot 分配并启动。计划为 1024 环境、128 拍、50000 轮，实际 OOM 才按 768、512 顺序在新目录重开。每轮采样、反传、重放和 KL 检查都使用同一 α、同一标准差和同一 β。第 1 轮、每 25 轮与末轮保存 `latest.pt` 和 `student.pt`。前者含优化器和未完成的证据窗口，后者用于 Play、推理和导出。原单卡续训仅接受本次训练目录中的同协议 latest。新增多进程入口始终从零启动并拒绝续训。不要从 CPU 测试或夹具续训。

## 模型、动作和证据

- `rl_gait_init.fresh` 从随机参数构造 compact K-Trajectory-V5。保留 ToF、同步记忆、Transformer、落足图、轨迹 5×2 和 V4 摆动缓存。Actor 只接收部署本体和相位共 44 维、5 维局部航点、ToF 与时序信息及其派生状态。原始 288×190，策略 72×42。没有教师、旧 student、动作数据、模仿损失或教师接管。保留共享格式中的 `task=toys-distill` 和 `teacher_speed` 等兼容字段。训练身份看 `experiment=V5-Direct` 和 `source_sha256=null`。
- 控制 50 Hz，物理 5 × 4 ms，每个控制周期更新相位 0.033。对角 Trot 1.65 Hz，支撑占空 0.60，标称速度参数 0.30 m/s，支撑行程 0.21818 m，抬脚 0.073 m。实际前进看 `deterministic_forward_mps`。名义控制只读部署信号和几何。倾角与陀螺前视合成量在 0.085 至 0.205 间平滑切换反馈增益，先约束可达范围，再求一次解析 IK。名义关节步进限幅 0.20 rad 后按观测 q、qd 限制 PD 请求，驱动 80/4、32 Nm。残差每腿上限 0.05 / 0.07 / 0.08 rad。
- PPO 在未截断的高斯变量 z 上计算 log probability。辅助分支使用 `nominal + 0.25*tanh(z)`，直接分支使用 z。两支分别换算并裁到关节限位，输出从直接目标向辅助目标按 α 线性插值。α>0 的回放标成 IK 辅助。α=0 立即返回纯策略目标，完全绕过名义步态。玩具训练的反事实分叉仍独立使用物理和几何求解，不能替换 live 命令。
- 初始 α=1。上一个完整判定窗口和前一窗口均通过时，每次更新后减 1/5000。条件失效暂停，已减少的部分不恢复。自 #40001 起按同一步长强制退火，最迟 #45000 更新后严格为 0。#45001–50000 全程零辅助。日志分别写 `teacher_fraction`、`ik_alpha`、`ik_next_alpha`、`risk_beta`。软步态奖励和 IK 动作混合独立。
- 约 40% 通道为确定性学生，负责课程和分叉来源，约 60% 为采样学生，负责 PPO。按真实时钟在每次有玩具的 rollout 选择一个可在 10 拍内着地的早摆取样时刻，轮转打破平局。命中时重新核对有效性、卸载与通道角色。两条参考分叉逐子步比对已经过混合及控制延迟的 live 命令，另验轨迹和接触。任一不符即剔除来源。
- 广义预测窗口为 40 / 80 / 120 / 200 ms。动态 FOOT 仅计玩具接触 >0.5 N，保留整腿与 >60 N 重击的 200 ms 事件。三项 BCE 等权，排序同源同腿、完整结果，权重 3:1:2，排除转嫁给其他腿或硬撞的替代动作。预测头与控制梯度隔离，风险特征 detach。
- 空场无玩具预测标签和分叉，β=0。其余阶段只在布局边界更新 β。过去 12 个完整布局至少 8 个有可比信息，合计至少 64 组，均值 ≥0.55，至少 75% 有信息的布局高于 0.5。每足另需 ≥8 组且排序高于 0.5。满足时每图加 2/12，上限 2，否则清零。V4 在早摆写一次、随摆动衰减、支撑时清除。单步动作变化或训练配对率无法证明碰撞减少。

## 课程

从第一拍启用完整 deploy DR、Mix I 和重 V25。起点为 X=−0.45 或 −0.95 m，前方 2.2 m 方阵，玩具严格在 16×16 网格各自格内。中间航点沿当前射线缩至格线，终点指引位于方阵外，无需读取玩具布局。

密度依次为 0、1、2、4、8、16、24、48、80。每 25 轮换图，每 4 图一次等权判定，每图至少 256 个完成的确定性回合。到达率 ≥65%，跌倒 ≤10%，出界 ≤20%，温和到达 ≥50%，支撑与摆动一致性 ≥70%，无故障。连续两个达标窗口升一级，连续两个不合格窗口降一级，分母不足保持并清除连续计数。巡检关注各图分母、跌倒、出界、超时、数值重置、真实接触和四足独立证据。

## 仅 CPU 复核

跨机器验证请用 [仓库内命令](AGENT_HANDOFF.md)。下列历史记录仅适用于另有本地 `../cpu.sh` 的原工作目录，所有测试另取新目录。固定触碰夹具会把小盒子放在起步附近并指定两次取样拍，只用于验证标签和梯度。密集夹具仅改变密度，沿用普通的前方方阵和真实取样调度。边界夹具人为推进计数，仅执行三次更新。

```bash
../cpu.sh smoke check-gate --num-envs 24 --batch-envs 6 --iters 8 --seed 31517
../cpu.sh smoke check-pure --num-envs 24 --batch-envs 6 --iters 8 --seed 31517 --gait-mode slow
../cpu.sh py -m tools.v5_fork_probe --out ../evidence/check-pin
../cpu.sh py -m tools.v5_fork_probe --mid-fade --out ../evidence/check-pin-half
../cpu.sh py tools/v5_layout_probe.py --out ../evidence/check-switch
../cpu.sh py tools/v5_layout_probe.py --dense --out ../evidence/check-dense
../cpu.sh py tools/v5_boundary_probe.py --out ../evidence/check-deadline
../cpu.sh test student/forget_me_not/t1/test_{v5_direct,nominal_gait,foot_rank,trajectory_bias,trajectory_guard}.py
```

`--mid-fade` 另从零做一次空场 PPO 更新，把本次优化器的进度移到 #42500，核对 α=0.5 附近两条参考的实际执行。四足正负标签、参数更新和隔离检查使用标准 pin 测试。

交付前检查最终 student 的 α=0、零辅助轮数、完整回放和运行时延迟。ONNX 默认使用 ONNX Runtime。离线环境可加 `--reference` 验证参考执行，需单独验证目标运行时及实机。两张图共享 FP32 权重，目录合计上限 15,000,000 字节。

```bash
run="$(dirname "$PWD")/runs/v5-direct"
bash ops/play.sh "$run" --offline --require-zero
../cpu.sh deploy "$run/student.pt" --ticks 250
../cpu.sh export "$run/student.pt" --out ../evidence/deploy-50000 --ticks 250 --require-zero-ik
```
