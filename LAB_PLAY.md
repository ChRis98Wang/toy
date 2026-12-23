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
| F | 同时显示或隐藏足端扫描中心、采样点和四足高程图，默认显示 |

## 看懂足端扫描

打开窗口即能看到 FL、FR、RL、RR 四组 **9×9** 采样点。相邻点间距 **2.5 cm**，单足覆盖 **20 × 20 cm**。粉色标记是教师 FPM 预测的扫描中心，白色标记是独立的落足目标。蓝色点代表平地或低于等于 6 mm 的表面，黄色点代表更高的表面。为便于辨认，点球的底部贴在采样高度上。右上角按四足顺序显示局部高程，向上为机身前方，向左为机身左侧，颜色对应 0–7 cm。

采样点来自这次动作使用的观测和扫描偏移，随观测航向旋转。暂停首帧提前计算的动作会在第一步复用。单步后画面显示执行后的姿态和产生本步动作的采样，重置前的最后一帧也保留这一对应关系。预热权重使用固定中心时显示 `Fixed`，旧版 5×5 权重按实际尺寸显示。

`python -m tools.lab_play` 和 `./play.sh` 均可加 `--no-fpm` 隐藏，运行中按 F 恢复。旧版 `./play.sh` 还可用 1、2 分别切换中心和采样点，`--clean` 会隐藏诊断层，可加 `--fpm` 单独打开场景中的足端扫描。`--reference` 只运行参考步态，没有教师输入可显示。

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

## 足端接触与旧版回放

在更新过的 Toy C-DR 工作区指定冻结权重。旧版编号脚本可能仍指向归档源码，请直接用新工作区的入口，或把编号脚本的执行目录改到这里。以下示例的 `TROT_PT` 指向 20 号高速 Trot 的实际权重，建议核对控制台轮次 13998 和玩具数 64。

```bash
: "${TROT_PT:?请设置 20 号权重的绝对路径}"
./play.sh --checkpoint "$TROT_PT" --training-scene --waypoint-seed layout --paused
./play.sh --checkpoint "$TROT_PT" --training-scene --waypoint-seed layout --headless --contact-cone checkpoint
./play.sh --checkpoint "$TROT_PT" --training-scene --waypoint-seed layout --headless --firm-floor
```

- 旧版 mjlab 默认关随机域。安装了原厂 STL 时按 G 在足端碰撞体和原始外观之间切换，或用 `--foot-view mesh` 打开原始外观。G 只切换脚和轮子可见性，机身姿态、关节角、网格坐标和接触计算不变。没有 STL 时显示碰撞几何。T1-V2 原厂前足 STL 在 home 站姿下比半径 22 mm 的球底低约 4.63 mm。
- 两个 Play 入口都显示有符号的地面间隙，负值表示碰撞几何穿入地面。末尾 JSON 的 `max_floor_penetration_mm` 依 FL、FR、RL、RR 记录正的最大下陷量。每 20 ms 用重置前姿态计算，后轮考虑轴倾角、半径和半宽。它不统计 4 ms 子步之间的峰值，也不表示与玩具的间隙。
- 交互回放和无窗口 Play 默认使用 `elliptic` 摩擦锥，旨在减小高摩擦下的下陷。它可能改变轨迹和接触力。要核对旧训练，两个入口均可用 `--contact-cone checkpoint`，无此字段的存档按 `pyramidal` 处理。教师评估默认跟随存档，Lab 评估可显式覆盖。教师训练保持原默认，切换接触模型需另起实验，不能在原进程中切换。
- 仅旧版且关闭随机域时可显式加 `--firm-floor`，将地面接触时间常数设为 10 ms 并让地面材料优先。该选项改变物理响应，不应用它比较教师质量。64 玩具、种子 7、扇形航点、100 步 Trot 参考步态的一次 CPU 对照中，原模型和椭圆锥加硬地面模型的四足最大下陷分别为 9.86 和 4.93 mm，前进距离也从 0.594 变为 0.432 m。该测试没有加载任何训练权重。
