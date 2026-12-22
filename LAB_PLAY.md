# Isaac Lab 3.1 教师 Play

在 Toy 教师仓库根目录使用训练时的 Isaac Lab 3.1 环境和 `assets/t1.xml`。先按 [Isaac Lab 环境说明](ISAACLAB_31.md) 配好依赖。交互模式需要图形桌面和 Pillow。建议只暴露一张空闲 GPU。

```bash
export PT=/path/to/frozen_teacher.pt
python -m tools.lab_play --checkpoint "$PT" --device cuda:0
```

脚本在单个 `LabEnv` 中运行冻结教师，每个控制步由 Isaac Lab 物理后端推进。CUDA 上默认使用物理图。窗口只将状态复制到独立的 MuJoCo 模型和数据中绘图，显示自动重置前的最后一帧，不写回仿真。关闭窗口即可退出。

| 按键 | 操作 |
| --- | --- |
| 空格 | 播放或暂停，打开时默认暂停 |
| 右方向键 | 前进一步并暂停 |
| R | 在同一场地重置回合，重新抽取初始状态和随机域 |
| V | 切换跟随、全场、俯视镜头 |
| W | 显示或隐藏航点、终点 |
| M | 显示或隐藏四足的有效落足目标，白色标记 |

## 选择场地与时限

```bash
python -m tools.lab_play --checkpoint "$PT" --toys 80 --seed 980001 \
  --toy-shapes rich --camera top --no-paused --once
```

- 默认读取教师存档的速度、步态时钟、玩具数量、种子与随机域。窗口中的 `ref` 是步态参考速度，`vx` 是实测世界坐标前向速度。`--speed 0.5` 只让画面慢放，不改变控制周期或教师速度。
- 玩具形状优先使用 `--toy-shapes classic` 或 `--toy-shapes rich`，其次读取存档的 `record.toy_shapes`，旧存档缺失该项时使用 `classic`。
- 存档无场地协议记录时采用 112° 扇区、末航点前移 0.15 m、18 秒。成功线仍要求机身基座 x 严格大于 3.12 m。复现旧协议可加 `--fan-fov-deg 60 --finish-lead-m 0 --episode-seconds 18`。时限还可选 20 或 22 秒。
- 默认循环播放。`--once` 在第一个回合结束时退出，`--no-paused` 自动开始。若需要复现首个回合，请用相同参数重启进程。

## 无窗口检查

```bash
python -m tools.lab_play --checkpoint "$PT" --headless --steps 10
python -m tools.lab_play --checkpoint "$PT" --headless --device cpu --toys 4 --steps 3
```

无窗口模式只跑一个回合。去掉 `--steps` 会使用完整预算。短测提前停止会报告 `truncated`，不改变策略倒计时。终端 JSON 包含终止原因、控制步数、时间、末位置与物理图回放次数。CPU 不使用 CUDA Graph，GPU 排查可临时加 `--no-lab-graph`。多场地成功率和落足精度请用[分档评估](EVAL_TEACHER.md)。
