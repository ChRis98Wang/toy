# T1 落点锁定实验 · planc 分支

**要验证的问题**　每次摆动只给一次世界坐标落点，让策略、IK 教师、奖励、价值网络和想象轨迹跟踪同一个目标，能否让 T1 在密集玩具间更准、更稳地落地？同时比较达到同一无碰到达率需要多少时间。

本分支从 [toy 的 eb760af](https://github.com/ChRis98Wang/toy/commit/eb760afd8b70546bb55676ef71bd2202ce9cd91b) 开发，借鉴 [Walk the PLANC](https://arxiv.org/abs/2601.06286) 的同步参考思路。保留 T1 的 TGI 学习器和特权几何，首版只验证 A、A1、B。暂未加入 CLF、联合动力学选点、变步时、视觉学生和闭环 ToF。仅用于仿真。

## 服务器上第一次跑

在已有的 toy 目录运行。确认没有会被切分支覆盖的本地修改。沿用原先简化过的 T1 模型和环境，Git 不保存模型、工作站日志或权重。

```bash
cd ~/mjlab_ws/toy
git fetch origin refs/heads/planc:refs/remotes/origin/planc
git switch planc
git pull --ff-only origin planc
test -s assets/t1.xml && sha256sum assets/t1.xml
# 只在尚未装好 GPU 版依赖时执行
test -x .venv/bin/python || bash install.sh cu128

# 示例选择一张空闲卡。物理卡号按服务器情况设置
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
bash planc.sh smoke
```

默认使用可见设备里的 `cuda:0`。自定义环境设置 `T1_ENV=/绝对路径/venv`。预检用 16 件玩具、固定布局 101，执行一次完整更新。首次 Warp 编译可能较久。成功后输出目录内有 `experiment.json`、`metrics.jsonl`、`progress.json` 和 `latest.pt`。先核对 `bptt_steps=32`、`wm_window=8`、`imagination_batch=2048`、各项损失有限以及策略梯度非零。若显存不足，先诊断这一项，`--imagination-batch 256` 只用于缩小测试，正式对照统一使用 2048。

### 从头训练和评估

```bash
# B 的默认严格课程。从 16 件开始，首碰任一子步超过 0.5 N 终止
RUN="runs/planc-B-$(date +%Y%m%d-%H%M%S)"
OUT="$RUN" bash planc.sh train

# 训练结束或另开终端读取已写完的存档。每个布局运行 0 和 0.5 两个起步相位
bash planc.sh eval --checkpoint "$RUN/latest.pt" --toys 0 16 --seeds 101 102 103

# 断点续训。使用新的输出目录，延续同一个总预算和课程
bash planc.sh train --resume "$RUN/latest.pt"
```

脚本默认 B、64 环境、每环境 40 步、单次 3600 秒、累计预算 86400 秒。单次时长可用 `SECONDS_LIMIT=14400` 设置。原始 Python 入口 `tools.strict_timed` 默认仍为 A。第一次创建分支后如已处于 planc，后续仅需在该分支上 `git pull --ff-only origin planc`。不要在正在训练的同一工作目录中切换代码。

- 不设 `OUT` 就会为每次命令创建独立目录并打印路径。每次续训选择最新目录的 `latest.pt`。首次更新立即存档，之后默认每 300 秒及结束时存档。每次还会写一份 `part-*.zip`，长训留意磁盘空间。
- `--resume` 要求代码、模型、变体、随机种子、采样规模、接触协议、任务和预算匹配。恢复网络、优化器、归一化、随机数状态和课程计数。重建仿真，未完成的回合会重新开始。固定场预检不用于恢复正式课程。
- 要复用已有 170 维小跑策略，用 `bash planc.sh train --init-from /path/to/latest.pt`。只迁移 Actor、WM、FPM 和对应归一化，重建 Critic、优化器和课程。B 的最后 8 维含义有变化，请重做评估。只加载可信存档。
- 需要碰后继续走和按完整回合计数时，使用 `bash planc.sh train --continue-on-contact`。评估时同样加上 `--continue-on-contact`。不要将两种协议的碰撞次数直接比较。
- 不带权重运行 `bash planc.sh eval --toys 0`，可先检查空场零残差参考。如果这一步也反复跌倒，先检查模型、关节顺序和初态。B 存档用本分支的 `tools.paired` 评估，老版查看器没有世界坐标计划状态。

## 三组实验

| 变量 | 行为 | 主要检查 |
|---|---|---|
| A | 原始逐帧选点、原 IK 教师、独立奖励和扫描 | 对照组 |
| A1 | 相同硬筛和排序，静态空间索引、同状态复用选点、FK、当前探针净空和 FPM 更新后的扫描 | 奖励、坏落足事件、Actor 梯度、一次更新的误差，单轮耗时 |
| B | 在 A1 上为每次摆动提交世界目标，支撑期保留预览，真实和想象共用计划状态机 | 目标跳变、首次有效触地误差、漏步、起步跌倒和无碰到达率 |

A1、B 跳过训练器没有使用的 mjlab 观测回调，直接由保存的状态构造网络输入。三者保留 250 Hz 物理、50 Hz 控制、1.65 Hz 小跑、0.20 m/s、170 维 Actor、12 维关节残差、32 步 BPTT 和 8 步 WM 监督。后轮仍为被动阻尼。A1 的索引按物体相交格建表，溢出回退精确全量检查。B 对有效计划停止重选，遇到无解则在上一个已执行的转移结束回合。

B 的实测触地先区分地面和玩具，要求已经离地。提前着地只结算一次，超出计划触地时刻 60 ms 仍未有效落地记为漏步。地面触地单独用于 B 的 FPM 监督。教师按腿屏蔽无效 IK。想象从当时的计划快照开始，未来触地由 WM 预测，离散选点和状态切换不反传。连续接触增量、足端运动学和距离仍传梯度。基线的坏触地截断保留。

### 可复核的比较

```bash
bash planc.sh test
bash planc.sh trace
.venv/bin/python -m tests.test_index

# 固定同一张 GPU，依次测试，不要同时争用
for toys in 16 96; do
  for variant in A A1 B; do
    PLANC_VARIANT="$variant" bash planc.sh train --fixed-toys "$toys" \
      --layout-seed 101 --train-seed 7 --env-seed 101 --iters 120
  done
done
```

每组去掉前 20 轮，比较后 100 轮 `iter_ms` 中位数、`real_steps_per_s` 和 `peak_cuda_mib`。若时间先到，延长单次上限。分项 `wm_update_ms`、`fpm_update_ms` 包含各自反传，避免重复相加。单轮统计不含环境创建、存档和独立评估，比较训练总时间时计入这些耗时。B 动态收集换步索引可能触发 GPU 同步，需实测。改变并行数也会改变真实样本和想象步数之比。

评估写入 `episodes.jsonl`、`episodes-summary.json` 和逐回合 `trace/*.npz`。按 `clean_goal_rate`、`reasons`、`first_body`、`toy_events_per_net_m`、`peak_p95_n` 和逐腿 `error_p95_m` 比较。A/A1 的误差参考执行后重选点，B 的误差参考提交点，二者不可作为同一定义直接排名。B 训练日志里的 `plan_error_p95_cm` 使用控制帧末端 FK 代理点，评估另记有效控制周期内首个受力地面子步的压力中心。漏步和回合终止时未落地的计划分开记录。

建议先在空场排除起步问题，再看 16 件无碰到达率，最后进 64/96 件。101～120 用于调试，301～320 可作验证，401～450 留作最后评测。相同初态重复仿真不等于独立样本。正式结论应按布局配对、多训练种子复测，比较相同墙钟时间及相同真实采样量。无碰到达率必须包含跌倒、超时、无解和越界。

## 当前证据与边界

- 16、64、96 件玩具各 20 个布局，四腿共 174,240 次离线选点。A 与 A1 的目标索引、坐标、有效位完全一致。固定 seed 101 左前第 9 次摆动，原目标发生 19.07 cm 跳变，B 在该摆动内保持不变。
- CPU 合成批次保留完整网络和时间跨度，缩小采样数。A 和 A1 的 32 步奖励、终止、坏触地事件一致，一次更新后 Actor 参数最大绝对差低于 1e-6。B 第 32 步奖励对首步动作的梯度非零。这只验证梯度路径可用。
- 使用本地合成测试模型跑过 CPU MuJoCo Warp 的训练更新、存档恢复、严格与继续模式、双相位评估。正式模型没有上传。实际 T1 的落足误差、通过率和 GPU 提速均未测。
- 中心点合法无法保证足底、前小腿或后轮滚动路径有足够余量。若 B 消除了目标跳变，真实误差却没有下降，先按腿检查教师饱和、跟踪与接触时序，再单独做足底裕量及路径净空实验。
