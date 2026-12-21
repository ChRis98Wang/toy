# Toy · Waypoint Cat + ContactRisk · Isaac Lab 3.1

本分支把 `experiment/isaaclab-3.1-tgi` 的无窗口采样与 `experiment/mj-waypoint-cat-risk` 的 Waypoint Cat 合在一起。学习器沿用 TGI、FPM、轮端 WM、ContactRisk 和 32 步可微想象。物理使用 Isaac Lab 3.1 的 SimulationContext、自定义 PhysicsManager 和 MuJoCo Warp 4.1。保留 T1 MJCF 的关节和碰撞体编号，无需启动 Kit 或视觉渲染。没有引入 PPO。本文的 `cat-waypoint-risk` 为原版预设。C 组请使用 [cat-waypoint-c-dr](LAB_CAT_C_DR.md) 及对应验收命令。原版无教师 Trot 和 Cat 保留在原 Lab 分支。

## 1. 使用已装好的环境

在已有 Toy 仓库根目录执行。假设已激活独立的 Lab 3.1 Python 环境，并有获准使用的私有 T1 简化 MJCF。软链接只指向本机模型。已有检出可直接进入该目录。不要在此环境混装老版 mjlab。

```bash
root=$(pwd -P)
test -s "$root/assets/t1.xml" &&
git fetch origin experiment/isaaclab-3.1-waypoint-cat-risk &&
git worktree add --detach ../toy-lab-cat-risk FETCH_HEAD &&
cd ../toy-lab-cat-risk &&
ln -s "$root/assets/t1.xml" assets/t1.xml
git log -1 --oneline
nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.used --format=csv
```

用一张已确认空闲、分配给本实验的卡。以下以单卡桌面的 GPU 0 为例，进程内映射成 cuda:0。若调度器已隔离 GPU，保留调度器的绑定。依赖版本见 [requirements-lab31.txt](requirements-lab31.txt)。现有环境先检查，缺包时另建 Python 3.12 环境，用 `uv pip install --torch-backend cu130 -r requirements-lab31.txt`。驱动、Warp JIT、显存和图回放都以上机测试为准。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export WARP_CACHE_PATH="$HOME/.cache/warp-toy-lab31"
mkdir -p "$WARP_CACHE_PATH"
export TOY_CUDA_GRAPH=1 TOY_COMPILE=1 TOY_FUSED_WM=1 TOY_NET_PRECISION=fp32
export WM_BATCH=1024 IMAGINATION_BATCH=4096 IMAGINATION_MICROBATCH=2048
python - <<'PY'
from importlib.metadata import version
from pathlib import Path
import torch, warp as wp
assert Path("assets/t1.xml").is_file()
for pkg, expected in [("isaaclab","3.1.0"), ("mujoco","4.1.0"), ("mujoco-warp","4.1.0"),
                      ("warp-lang","1.20.1"), ("torch","2.11.0")]:
    actual = version(pkg)
    print(pkg, actual)
    assert actual.split("+")[0] == expected, (pkg, actual, expected)
wp.init()
assert torch.cuda.device_count() == 1 and wp.is_cuda_available()
print(torch.cuda.get_device_name(0), torch.version.cuda)
PY
python -m pytest -q -rs tests/test_lab_physics.py tests/test_lab_faults.py tests/test_lab_contacts.py tests/test_lab_waypoint.py tests/test_lab_quarantine.py tests/test_physics_wm.py
```

## 2. 先过一次正式规模的短测

跑 20 轮，覆盖第 10 轮以后的求解、自动重置、固定扫描和 FPM 扫描。仅短测把阶段切换提前。`--lab-rebuild-check` 在第 7 轮开始前主动销毁已运行过 Actor 图的场景，再用同一布局重建，验证两套图都能重新工作。此项仅限新建短测，正式课程按原计划换场。不要拿短测存档续正式训练。验收器读取自己生成的本地权重、逐轮日志和进度文件，分别给出两个扫描阶段稳定回放时的吞吐和 P50/P95 耗时。第一次编译与捕获单独看，不能拿它估算全天速度。

```bash
envs=2048
check="runs/lab-check-$envs-$(date +%s)"
python -m tools.strict_timed --lab-task cat-waypoint-risk --device cuda:0 --lab-graph \
  --physics-wm timed --risk-feedback on --event-weight 2.5 \
  --num-envs "$envs" --rollout 40 --seconds 3600 --max-iters 20 --lab-rebuild-check \
  --wm-only-iters 1 --fpm-bootstrap 6 --out "$check" &&
python -m tools.check_lab_run "$check" --num-envs "$envs" --min-iters 20 --require-rebuild
```

通过标准包括 5 个物理子步均有记录、固定和学习扫描各自捕图并持续回放、模型更新和损失有效、无隔离环境、存档轮次与指标一致。首个场景及每次换场的首个控制周期用来预热物理图。每次切换扫描或场景后用 3 次真实 Actor 更新预热，第 4 次捕获并回放。课程切换会重新分配碰撞与地形数据。短测期间没有触发重置时，`reset_replays_this_iter` 可以为零。

### 共享桌面的 4090

以实际空闲显存为准。单卡桌面保留原有显示进程。使用上面的 4096 个想象起点、2048 微批，每次更新复用一张固定形状的 Actor 图，两组各展开 32 步。分组保存 Critic 特征、目标与掩码，按起点数加权累积策略梯度，合并后只裁剪和更新一次。步级指标按有效步数加权。噪声按组抽取，切换微批时相同种子不保证逐元素相同。学习扫描和固定扫描使用各自的图。

| 总起点 | 微批 | 稳定期每轮 Actor 回放 | 建议用途 |
|---:|---:|---:|---|
| 4096 | 2048 | 2 | 共享显卡先测这个配置 |
| 4096 | 1024 | 4 | 显存仍紧张时重测 |
| 4096 | 4096 | 1 | 独占显卡且实测余量够时对比吞吐 |

旧终端可能保留 4096 微批，须重新执行上面的 export。微批小于总起点时必须整除。Actor 捕获前的三轮预热若出现显存不足，会清理未完成的梯度并用更小的等长微批重做同一组起点。捕获或回放失败会保留错误并退出。若降档导致固定扫描缺少稳定回放样本，按实际微批换目录再测。正式训练手动导出短测通过的微批值。不要用短测权重续训。

短测报告中 `replays_per_update` 应与稳定期日志的 `actor_replays_this_iter` 一致。检查 `sampled_gpu_peaks` 中的 Torch 分配及预留峰值。它们不包含全部 Warp 和桌面开销。`min_sampled_gpu_free_end_mib` 为计时轮末整卡空闲量的最小采样值，轮内还可能更低。比较两个档位时看同一扫描阶段的 `stable_replay` 吞吐。遇到错误请保留第一次报错和当时的 `metrics.jsonl`。仅诊断时使用 `--no-lab-graph` 关闭 Lab 物理、重置和 Actor 图，或单独以 `TOY_COMPILE=0` 定位 Inductor。

## 3. 从零训练 24 小时

短测通过后，仍在同一终端、同一张卡执行。命令没有加载 B 或 C 权重。默认 16 个玩具、扇形随机航点、deploy 随机域、cat-smooth 四拍、stable-progress，碰撞后继续，完整回合达标才升级。正式版保留 WM/FPM 预热 300 轮，第 301 轮启动 Actor/Critic，第 1501 轮切到 FPM 中心。WM 8 步，BPTT 32 步，控制周期 20 ms，物理周期 4 ms。

```bash
out="runs/lab-cat-risk-$(date +%s)"
python -m tools.strict_timed --lab-task cat-waypoint-risk --device cuda:0 --lab-graph \
  --physics-wm timed --risk-feedback on --event-weight 2.5 \
  --num-envs 2048 --rollout 40 --seconds 86400 --budget 86400 \
  --snapshot-at 10000 --out "$out"
```

本轮先固定奖励、风险反馈、步态和课程，观察世界模型的影响。配对对照只换 `--physics-wm baseline`，另用新目录。要验证 Risk 的单独贡献，再固定同一 WM 并切到 `--risk-feedback shadow`。Shadow 会训练风险头，想象回报不扣其预测代价。保持事件权重一致，避免把触碰惩罚增强或续训带来的收益算到 Risk 上。

| WM 模式 | 送入 WM 的动作信息 | 附加条件 |
|---|---|---|
| baseline | 原有延迟加权指令 | 保留原轮端参数 |
| pd | 对平均目标计算一次限幅 PD 力矩 | 实际 Kp、Kd、PD 偏置和限幅 |
| conditioned | 同 pd | 163 维物理特征经 64 隐层编码成 32 维 |
| timed | 5 组 12 关节力矩的均值、时序偏差及延迟 | 与 conditioned 相同的编码器 |

每个环境保存 187 个物理量，24 个力矩上下限只供限幅。其余包含增益、偏置、质量、惯量、质心、负载、被动关节参数、地面及后轮参数。取自该回合实际采样值，在重置前快照。物理特权量只供训练 WM，Actor 输入仍为 396 维。感知延迟和观测噪声留在传感器路径。未来推力、未来接触和下一帧状态不会进入当前预测。

timed 按 0、8、12、16、20 ms 切换上条和本条关节目标。按子步起点的匀速近似计算 `q(t) = q0 + t·qd0`，使用含电机强度的增益计算 `clip(Kp·(q_cmd - q(t) + offset) - Kd·qd0)`。一个控制周期仍由 WM 预测一次状态转移。接触造成的子步加速度由模型学习。20 ms 延迟时，本条指令对当期驱动力矩的导数为零，下一周期经历史目标传回。冻结 WM 参数时保留对状态和动作的反传。

## 4. 故障与恢复

### 换场时 Warp 无法分配显存

课程结算后即使维持当前难度也会换种子。新布局前先保存最近完整更新与下一布局，停止使用旧的物理图、重置图和 Actor 图，释放旧的监督回放和梯度，清理 Torch 与 Warp 未用显存。正常训练步不执行这套清理。日志中的 `lab_free_before_release_mib` 和 `lab_free_after_release_mib` 分别记录拆场前及创建下一场前的整卡空闲量。训练目录短测报告的 `scene_rebuild` 提供同样信息。

在 2048 环境、每环境 64 个接触、32 次 CCD 迭代的配置下，`epa_pr` 单块需要 249 MiB。它随环境数线性变化。若此处仍然内存不足，优先把上方短测的 `envs` 换成 1536 或 1024。保留碰撞缓冲上限、迭代数、32 步反传与 4096 个想象起点。环境数减半后每轮新采样量也减半，需比较稳定回放的每秒采样量和同等时间内的策略效果。

### 从 3bfdeaa 的正式存档续训

补丁对上一版 Lab 训练器做了精确兼容匹配。保留原模型、XML、训练预算和课程设置。可调整并行环境数量。环境、回放数据与图重新构建，五个网络及优化器、课程和预热进度从存档读取。将 `old` 换为原正式任务目录，确认当前虚拟环境和 GPU 绑定正确。下面沿用 24 小时总预算，训练器扣除已完成时间。

```bash
old="runs/原正式任务目录"
export TOY_CUDA_GRAPH=1 TOY_COMPILE=1 TOY_FUSED_WM=1 TOY_NET_PRECISION=fp32
export WM_BATCH=1024 IMAGINATION_BATCH=4096 IMAGINATION_MICROBATCH=2048
python -m tools.strict_timed --lab-task cat-waypoint-risk --device cuda:0 --lab-graph \
  --resume "$old/latest.pt" --physics-wm timed --num-envs 1024 --rollout 40 \
  --seconds 86400 --budget 86400 --snapshot-at 10000 --out "runs/lab-resume-$(date +%s)"
```

### 求解器异常

参考 [Forget-Me-Not 的 EPA 修复](https://github.com/ChRis98Wang/forget-me-not/commit/051db6f635a031e522620520ba9bc1d10fc5f15c)。针对固定的 MJWarp 4.1 版本，在求解和捕获期间临时把 EPA horizon 从 24 扩到至少 64，随后恢复模块常量。保留已有的接触和约束容量。物理图同时捕获接触解码、轮端分区、13 个部位的力和每个玩具的峰力归约。图回放保持五次指令与推力写入，使用 Lab 3.1 的 `after_replay` 每个控制周期统一计时。局部重置图复用掩码地址，随机抽样在图外。每个控制步仍有一次完成标志读回，监督更新和优化器在图外。

- `numeric_reset` 按异常环境和控制步计数。`epa_reset` 是其中的子集。`lab_epa_hits` 等按物理子步计数。迭代数达到上限单独报告，不计作 EPA。
- 单环境 EPA、BADQACC 或非有限状态会终止该回合并计失败。该环境本轮的整列样本从学习器排除，历史回放中对应列也隔离至受影响记录被覆盖。这样 WM、FPM、Risk 及策略都不学习损坏的接触数据。
- 未知或结构性溢出、非有限动作、单轮故障超过 `max(2, num_envs // 100)` 或全部列无效时中断，检查 `numeric_faults.jsonl`。首轮和阶段边界保存。采样异常且进程还可正常写入时保存上一完整更新。断电、驱动崩溃或更新中断只能依赖最近写完的存档。
- 同代码同配置续训用原命令增加 `--resume "$out/latest.pt"` 并指定全新输出目录，保留原预算。恢复权重、优化器、课程和随机数，重建仿真与回放。跨后端用 `--init-from`，只接收匹配的 Waypoint Cat。跨 WM 架构只迁移 Actor 和 FPM，重新预热至少 300 轮。

## 5. 验证动作梯度与策略

```bash
python -m tools.wm_gradient --device cpu --checkpoint "$BASE/latest.pt" "$out/latest.pt" \
  --seeds 101 102 103 104 105 106 107 108 --offset 40 --toys 16 \
  --horizons 1 2 8 --output "runs/gradient-$(date +%s).json"
```

`BASE` 指向同一 Lab 任务的 baseline 输出目录。第一份权重生成公共轨迹，只对一个动作坐标施加正负扰动，后续指令保持相同。对照仿真中心差分与 WM 反向导数，按延迟、Kp、地面摩擦、随机强度分组。比较腿关节速度梯度余弦、L2 误差和前速导数误差。单列接触切换、饱和切换和提前结束样本。先核对有效数，尤其是延迟 20 ms 组的第二步响应。少量种子仅用于检查通路。

策略对照使用相同留出布局、相位和随机域，分别测 8、16、32、64 个玩具，比较无碰撞到达、轻碰到达、超时率、峰力尾部和前后宽 P95。课程最高级别与同难度成功率分别报告。

若用 Forget-Me-Not 训练视觉学生，带 IK 和无教师策略均可作为候选。记录限幅后的 12 维目标角、时间戳、上次指令和实际延迟，标签取传输延迟前的完整目标。学生只看已到达的 10 Hz 深度、50 Hz 本体历史和任务指令。不要把 IK 残差单独当作动作，也不要让学生读取仿真 DR 或未来帧。
