# Toy 混合难度蒸馏 · 两张卡并行对照

| GitHub 分支 | `bash distill.sh` 创建的学生 |
| --- | --- |
| `experiment/toy-distill-mix-a` | A 原 FMN 动作头，继续训练辅助落足预测 |
| `experiment/toy-distill-mix-b` | B 将学生自己预测的落足位移用于摆动腿关节修正 |

两个分支的默认实验由 `student/forget_me_not/t1/distill_variant.py` 选择，续训由存档选择。两个实验均从常规 Trot 学生存档派生。B 的关节修正从零开始，支撑相不修正，每个关节最多修正 0.08 rad。两组部署输入都只用 ToF、IMU、关节、内部时钟与指令历史、UWB 提供的航点。教师落点、高程、接触标签只用于训练。

### 环境

两个 Toy 分支都包含学生训练所需的 FMN 代码。可直接激活现有 Isaac Lab 3.1 蒸馏环境，或把 `PY` 设为其 Python 绝对路径。新环境参考 [Lab 安装](LAB_CAT_C_DR.md) 并安装 `requirements-student.txt`。在 Toy 根目录准备与训练时一致的私有 `assets/t1.xml`。仓库不包含机器人模型、日志或权重。

### 同一起点启动

在 Toy **B 分支** 根目录执行。设置 `RUN` 为已有常规 Trot 学生训练目录。要求 `latest.pt` 和 `frozen_teacher.pt` 齐全，使用 `trot-precision` 或 `trot-precision-sync`、V25、4 至 80 课程及落足辅助监督。不要使用教师权重目录、PPO、已带动作修正或已混合训练的存档。

```bash
: "${RUN:?学生训练目录}"
bash distill.sh --from-run "$RUN" \
  --control-out "${RUN%/}-mix-a" --out "${RUN%/}-mix-b" --until 10000 --prepare-only
```

两条打印出的 `bash distill.sh resume --resume …` 命令各自在一个终端运行。每个终端先将 `CUDA_VISIBLE_DEVICES` 设为一张不同的空卡。可以共用 B 检出目录，或分别在 A、B 检出目录执行。不要在运行中切换分支。`--until` 指累计轮数，必须大于原存档轮次。保留原环境数、采样步长、学习率、Adam、相机资产和冻结教师。若资产换过目录，补充 `--robot-mesh-dir` 指向相同的网格文件。输出目录必须全新。

只启动一个实验时，在目标分支省去 `--control-out` 和 `--prepare-only`，指定单卡，`--out` 对应本分支的实验。原有运行保持不动。配对生成只读取一次源存档，即使原任务继续写盘，A 与 B 的 `mixed_fork.json` 也有相同的 `source_sha256`。中断后使用各自文件里的 `resume` 命令。延长累计轮数时，原退出时刻保持不变。

### 课程与判定

每张新地图抽一次玩具数量，同张图中的并行环境共享布局。以下为抽样概率，各组内等概率。物理全强度和重度 ToF 的回合占比按续训进度变化，和本张图的玩具数独立。V25 原有按控制步数的强度预热仍保留。

| 派生后的进度 | 4 / 8 | 12 / 16 | 24 / 32 | 48 / 64 | 80 | 全强度物理 | 重度 ToF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–30% | 30% | 35% | 20% | 10% | 5% | 25% | 30% |
| 30–60% | 15% | 25% | 30% | 20% | 10% | 50% | 50% |
| 60–100% | 5% | 15% | 25% | 35% | 20% | 75% | 70% |

在续训进度 0%、10%、30%、60%、85% 处，教师实控抽样概率依次为 25%、15%、8%、3%、0%。每次改变接管概率都会换图，避免旧回合跨入纯学生阶段。每个回合从头到尾只有一个控制器。两组都取消固定示范环境、旧晋级门槛及停滞时的额外接管，保留在线教师逐步标注、FK 与碰撞前加权损失。已经开始的回合在换图时重置，未完成回合不计入结果。断点续训恢复抽样计划，环境与视觉记忆按原续训规则重新初始化。

`metrics.jsonl` 中 `curriculum=mixed`，关注 `mixed_variant`、`mixed_phase`、`mixed_progress`、`mixed_layout`、`toys`、`teacher_probability` 与实测 `teacher_fraction`。按玩具数、随机域和控制器分别汇总，分母为该组结束回合数。不要把抽到低密度场地看作降级。对比时冻结相同轮次的 `student.pt`，复用同一批留出种子。分别测 4、12、24、32、48、64、80 个玩具，先看纯学生轻碰达标率和到达率，再看峰力与事件数。B 还可以用 `--ablate-plan` 关闭动作修正复测。

### 回放和测试

```bash
bash distill.sh play --checkpoint "${RUN%/}-mix-b/student.pt" --toys 12 --seed 6001
PYTHONPATH="$PWD/student:$PWD" "${PY:-python3}" -m pytest -q student/forget_me_not/t1
```

`student/` 基于 [Forget-Me-Not 的 T1 版本](https://github.com/ChRis98Wang/forget-me-not/tree/eac8f39f0e932465fc48360ff4b188f05e9a6eb1) 提取蒸馏依赖。保留 [LICENSE](student/LICENSE) 和 [NOTICE](student/NOTICE)。本版本接入 Toy 的模型路径和训练入口，增加两种混合采样实验、恢复与测试。无需切换 FMN 仓库或额外安装其 Python 包。
