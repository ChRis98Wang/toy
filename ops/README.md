# V5-Direct 启动、监控与回放

以下脚本用于原单卡工作流，在仓库根目录执行，训练输出在相邻的 `../runs/`。先激活 Isaac Lab 3.1.0 环境或导出 `PY` 指向其 Python，准备已授权的 T1 XML、渲染网格和本机依赖。多卡请用 [distill.sh 入口](../AGENT_HANDOFF.md)。

```bash
bash ops/run.sh plan
bash ops/play.sh --check
```

由 Dot 分配空闲物理 GPU 后手动启动。这里以物理卡 `0` 为例。计划和正式入口都用 `distill.sh v5-direct`，单卡、1024 环境、128 拍、种子 31517、50000 轮和完整 deploy DR/V25。

```bash
bash ops/run.sh new 0
run="$(dirname "$PWD")/runs/v5-direct"
bash ops/monitor.sh "$run" --watch --save
```

中断恢复用 `bash ops/run.sh resume 0`，读取同一个目录的 `latest.pt`。实际 OOM 才依次用 `bash ops/run.sh new 0 768` 或 `bash ops/run.sh new 0 512`。相应输出为 `v5-direct-768` 或 `v5-direct-512`，保留原目录，后续监控和回放均指向实际运行目录。运行脚本使用训练入口的 GPU 预留机制，Dot 负责卡分配。

监控区分 `training_progress.live_iteration`、已保存的 `through` 和最新完整日志行 `latest_iteration`。最近 25 轮按组累加确定性和全部通道的完成回合，保留到达、跌倒、出界、超时和故障的分子、分母，零回合的比率为 `null`。同时显示 α、下一轮 α、β、教师比例、步态统计、分叉计数及四足配对数。逐足配对为同源轨迹排序的训练证据。空场标为 `unassessed_empty_course`，有玩具但无有效配对标为 `unassessed_no_pairs`。`--save` 更新 `../evidence/play/<run>/monitor.json`，Ctrl-C 结束前台监控。

## 由 Dot 登记每小时回放

每小时命令为 `bash ops/play.sh "$run"`。它核对训练进程的模块、`--v5-direct`、候选和输出路径，确认有已保存的 `student.pt`，并锁定录像，避免相互抢占。训练结束、训练进程不匹配、测试夹具、未存档或已有录像任务时跳过。活动训练中的录像保留至少 8 GiB 可用内存和 20 GiB 磁盘空间。

用现有调度器安排每小时一次，或由 Dot 在自己的用户会话运行下例。已运行的调度任务由 Dot 交接，以下仅供手动登记。

```bash
systemd-run --user --unit=sw-v5-direct-play-20261230 \
  --on-calendar='*-*-* *:33:40 Asia/Shanghai' --timer-property=AccuracySec=1s \
  -p Type=exec -p WorkingDirectory="$PWD" -p UMask=0077 \
  -p CPUWeight=5 -p CPUQuota=75% -p Nice=18 -p IOWeight=5 -p IOSchedulingClass=idle \
  -p MemoryHigh=4G -p MemoryMax=5G -p MemorySwapMax=0 -p RuntimeMaxSec=55min \
  /bin/bash "$PWD/ops/play.sh" "$run"
```

`../evidence/play/<run>/replay_latest.json` 指向最近结果。每次保留原子快照 `student.pt`、控制审计 `play.json`、逐拍 `tof.npz` 和无声 25 fps H.264 `preview.mp4`。实际轨迹来自同一候选的 `distill_play.main`，以保存课程、原生 CPU MuJoCo 动力学和完整物理/V25 DR 执行。显示使用同一拍的仿真机器人状态、完整 17 件 T1 网格和 llvmpipe，实测接触取该拍动作执行后且自动重置前的记录。每两拍选首帧，原始控制步进仍为 50 Hz。

画面显示 α/β、净 X、航点、实测接触和本拍 FL/FR/RL/RR 中心/base 候选的 200 ms 概率。不可用的候选显示 `unavailable`。每拍 NPZ 保留全部十候选及掩码、288×190 Raw ToF、72×42 策略深度、曝光标志和年龄，以及逐足接触峰值。视频会标明 `IK ASSISTED`；空场结果风险标为未评估，带玩具的录像属于单回合观察。实际保存后复核两路深度与风险摘要，并重新解码检查帧数。

## 离线检查

```bash
bash ops/play.sh "$(dirname "$PWD")/runs/empty-gate" --offline --steps 32
bash ops/play.sh "$run" --offline --require-zero
```

`--offline` 无需活动进程，结果更新 `offline_latest.json`。`--require-zero` 要求从检查点按原生流程载入严格零 IK 并录完整回合。`--toys N` 仅用于离线覆盖观察，结果中会记录覆盖；正式小时回放使用保存时的课程密度。可通过 `FFMPEG` 指定本地编码器。
