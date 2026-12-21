# C 组 · Isaac Lab 3.1 · Waypoint Cat + ContactRisk

本分支 `experiment/isaaclab-3.1-cat-c-dr` 的训练入口为 `--lab-task cat-waypoint-c-dr`。沿用 TGI、FPM、轮端多接触 WM 和世界系 IK 参考加策略补偿。Isaac Lab 的 SimulationContext 驱动 MuJoCo Warp。保持 `cat-smooth`、四足各 9×9 高程、扇形航点、`stable-progress` 和碰撞后继续的渐进课程。

| 固定设置 | 作用 |
|---|---|
| `deploy`、`timed` | 逐环境物理参数、五个 4 ms 子步的延迟 PD 力矩进入 WM。每个控制步 20 ms。 |
| `risk_feedback=on` | 保留几何 ContactRisk 的拟合与想象扣分。风险头只读间隙，随机域通过预测运动影响风险。 |
| `event_weight=3.75` | 每个新接触事件的权重。继续使用 0.5 N 接触阈值、每回合 ≤2 次且峰值 ≤60 N 的轻碰标准。 |
| WM 8 步、BPTT 32 步 | 监督拟合与想象共享 PD 和物理编码器。Actor 更新冻结 WM 参数，同时保留经由状态、动作和接触的梯度。 |

## 1. 拉取和准备

在已有 Toy Git 仓库根目录执行，假定当前终端已经激活 [Lab 3.1 专用环境](requirements-lab31.txt)。也可以将 `PY` 设为已有 Lab 虚拟环境中 python 的绝对路径。私有模型可从旧的 Lab 工作目录链接，保持原文件位置。

```bash
PY=$(command -v python)
model=$(realpath assets/t1.xml)
branch=experiment/isaaclab-3.1-cat-c-dr
test -s "$model" &&
git fetch origin "$branch" &&
git worktree add --detach ../toy-lab-cat-c-dr FETCH_HEAD &&
cd ../toy-lab-cat-c-dr &&
ln -s "$model" assets/t1.xml
git log -1 --oneline
```

共享桌面的 4090 先试 1024 环境。使用已分配的 GPU，下面以 GPU 0 为例。调度器已做隔离时保留原绑定。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export WARP_CACHE_PATH="$HOME/.cache/warp-toy-lab31"
mkdir -p "$WARP_CACHE_PATH"
export TOY_CUDA_GRAPH=1 TOY_COMPILE=1 TOY_FUSED_WM=1 TOY_NET_PRECISION=fp32
export WM_BATCH=1024 IMAGINATION_BATCH=4096 IMAGINATION_MICROBATCH=2048
envs=1024
"$PY" -c 'import torch, warp, isaaclab; assert torch.cuda.is_available() and warp.is_cuda_available(); print(torch.cuda.get_device_name(0))'
```

## 2. 先测 64 玩具、双图和换场

```bash
check="runs/check-cat-c-dr-$(date +%s)"
"$PY" -m tools.strict_timed --lab-task cat-waypoint-c-dr --device cuda:0 --lab-graph \
  --num-envs "$envs" --rollout 40 --seconds 3600 --max-iters 20 \
  --lab-rebuild-check --wm-only-iters 1 --fpm-bootstrap 6 --out "$check" &&
"$PY" -m tools.check_lab_run "$check" --lab-task cat-waypoint-c-dr \
  --num-envs "$envs" --min-iters 20 --require-rebuild
```

仅 C 的换场短测从 64 玩具开始。第 7 轮重建场景，同时切换到 FPM 中心。检查 `PASS`、两阶段稳定回放、`wm_dr` 及整卡空闲显存采样。该测试不能保证更大场景的显存余量。若 Actor 想象显存紧，先将微批改成 1024，总起点仍为 4096。若 Warp 在分配碰撞缓存时失败，降低并行环境数。重新用新目录做短测。正式命令采用验收通过的环境数和微批。短测权重仅用于验收。

## 3. 正式训练，二选一

同一终端执行。以下两个实验均从新目录和新预算开始。大约 24 小时为上限。用户自行启动和管理设备。

### 从零开始

```bash
out="runs/c-dr-fresh-$(date +%s)"
"$PY" -m tools.strict_timed --lab-task cat-waypoint-c-dr --device cuda:0 --lab-graph \
  --num-envs "$envs" --rollout 40 --seconds 86400 --budget 86400 \
  --snapshot-at 10000 --out "$out"
```

从 16 玩具开始。前 300 轮只更新 WM/FPM，第 301 轮开放策略与价值更新，第 1501 轮改用 FPM 中心。接触系数从 0.35 随策略训练时间升到 1，生效事件权重最终为 3.75。步态辅助项沿用原课程。

### 从旧 mjlab C 组迁移

使用已完成预热且处于全权重阶段的 C 组存档，如此次简报中保存的第 40504 轮。将 `C_PT` 设为本机可读的旧 C 存档绝对路径。旧 ⑤ 的第 21626 轮使用另一套事件权重，不能直接当作 C。其他初始化或消融请用 [原 Lab 预设](ISAACLAB_31.md)。

```bash
out="runs/c-dr-transfer-$(date +%s)"
test -s "$C_PT" && "$PY" -m tools.strict_timed --lab-task cat-waypoint-c-dr \
  --init-from "$C_PT" --device cuda:0 --lab-graph --num-envs "$envs" --rollout 40 \
  --seconds 86400 --budget 86400 --snapshot-at 10000 --out "$out"
```

保留 Actor、FPM、Critic、ContactRisk 权重及存档下一关卡的难度。加载后使用新布局，清空旧窗口、升降记录和优化器。旧 WM 输入 312 维，新 WM 输入 405 维，重新训练 WM。日志轮次从 1 开始，`init_iteration` 标记来源。FPM 从第一轮提供扫描中心。预热期间更新 WM/FPM，前 300 轮冻结策略和价值网络。第 301 轮从 Actor 学习率 1e-5 开始，接触与步态系数保持 1。核对 `lab_c_transfer=true`、`init_wm_transferred=false` 和 `fpm_active=true`。

本分支正式训练中断后，使用同版本、同预算的 `--resume "$out/latest.pt"`，去掉 `--init-from` 并另指定新输出目录。恢复模型、优化器和课程，重新建立仿真场景和图。不要混用其他版本的存档。

## 4. 确认随机域已参与学习

每个环境在自动重置前保存旧回合的 187 维物理快照。24 维静态力矩上下限用于限幅，其余 163 维经 64 隐层编码为 32 维。输入包括实际电机增益、偏置、质量、惯量、质心、负载、关节被动参数、地面摩擦和恢复系数目标、滚动摩擦及轮惯量。指令延迟通过五个子步的切换和 60 维去均值力矩序列显式输入。WM 首层接收 312 + 32 + 60 + 1 维。监督窗口内只编码一次，跨重置的损失会被屏蔽。命令历史仍逐步更新。

Actor 保持 396 维。观测偏置、噪声和感知延迟沿观测通道作用。初始状态通过当前状态反映，未来推扰不会提前提供给模型。具体工程范围见 [deploy 参数](DEPLOY_DR.md)。时序 PD 采用子步匀速近似，真实碰撞和滑移响应由 WM 学习。

| 日志 | 检查项 |
|---|---|
| `metrics.jsonl` | `physics_dim=187`、`wm_input_dim=405`、`actor_input_dim=396`。检查 `wm_dr_latent_std` 与裁剪后的 `wm_dr_encoder_grad`，注意持续为零的异常。 |
| `wm_full_starts`、`wm_weak_starts` | 每轮最后一次 WM 更新采样的满幅、弱扰动起点数。将对应 `wm_full_dyn1_sum` 或 `wm_weak_dyn1_sum` 按窗口求和再除以同组总起点数，得到单步归一化动力学误差。无样本则留空。包含轮碰加采样。 |
| `episodes.jsonl` 的 `dr` | 按回合记录强度、命令与观测延迟、摩擦、滚动阻力臂、左右轮惯量倍率、平均 Kp/Kd 和绝对 PD 偏置均值。可在同一玩具数与布局下对照超时、峰值力和轻碰达标。 |
| `dr_resolved.json` | 每次场景重建时的随机化清单与部分环境读回值。 |

分组损失和非零梯度只能证明训练链路工作。判断动作梯度可靠性时，再按 [物理梯度验证](ISAACLAB_31.md) 比较仿真有限差分，保持布局、动作和相位一致。性能验收用同一组留出种子与相同难度，分别看无碰撞到达、轻碰达标、事件数、峰值和超时。
