本分支默认新实验见 [Mix E 锁定摆腿落点](STUDENT_E.md)。另见 [Mix D 显式 ToF 记忆](STUDENT_D.md) 和 [Mix C 学生全程实控](STUDENT_C.md)。下文为 A/B 对照。

# Toy 混合难度蒸馏 · 两张卡并行对照

| GitHub 分支 | `bash distill.sh` 创建的学生 |
| --- | --- |
| `experiment/toy-distill-mix-a` | A 原 FMN 动作头，继续训练辅助落足预测 |
| `experiment/toy-distill-mix-b` | B 将学生自己预测的落足位移用于摆动腿关节修正 |

两个分支的默认实验由 `student/forget_me_not/t1/distill_variant.py` 选择，续训由存档选择。可用冻结教师从零训练，也支持从同一份旧学生存档派生。B 的关节修正从零开始，支撑相不修正，每个关节最多修正 0.08 rad。两组部署输入都只用 ToF、IMU、关节、内部时钟与指令历史、UWB 提供的航点。教师落点、高程、接触标签只用于训练。

### 环境

两个 Toy 分支都包含学生训练所需的 FMN 代码。可直接激活现有 Isaac Lab 3.1 蒸馏环境，或把 `PY` 设为其 Python 绝对路径。新环境参考 [Lab 安装](LAB_CAT_C_DR.md) 并安装 `requirements-student.txt`。在 Toy 根目录准备与训练时一致的私有 `assets/t1.xml`。仓库不包含机器人模型、日志或权重。

### 续训原双卡实验

保留原来的 `sizing.json` 和 A、B 目录。仅恢复 A 时只需确认 A 已退出、卡上没有外层脚本再启动 A。B 仍在训练时请保留原终端，新开终端在更新后的独立 Toy 检出目录运行，使用原 Isaac Lab 环境和相同的 `assets/t1.xml`。将 `OUT` 设置为原双卡输出目录的绝对路径。

24 GiB 卡在采样时遇到 Warp 图回放显存不足，可以单独降低 A 的并行数。先去掉 `--start` 可预检并打印恢复命令。

```bash
: "${OUT:?请指定含 sizing.json 的原双卡目录}"
bash distill.sh recover --only A --gpus 3 5 --out "$OUT" --num-envs 2048 --batch-envs 64 --start
```

两张卡都已退出时，可以按各自最近存档的并行数一起恢复。

```bash
: "${OUT:?请指定含 sizing.json 的原双卡目录}"
bash distill.sh recover --gpus 3 5 --out "$OUT" --start
```

- 仅恢复其中一张卡可以加 `--only A` 或 `--only B`。仍按 A、B 顺序指定两张卡。恢复前校验所选学生的 `latest.pt`、冻结教师、机器人资产、采样计划和动作头。缺档就报错。已达目标轮次的学生会跳过。
- 续训保留学生权重、Adam、采样长度和原混采计划。反传微批默认取原值和 64 的较小值。每组从最近完整存档的下一轮继续，重新初始化该布局的回合与视觉记忆。存档后未保存的轮次会重跑。原始日志保留，新增 `A.resume-*.log` 和 `B.resume-*.log`。
- `--num-envs` 只允许维持或减少混采环境数，降配后第一次更新立即存档。保留历史实际样本数，不改原始 `sizing.json`。后续省略并行数会沿用各自最新存档的值。混采和教师退出仍按轮次调度。两组并行数不同时，请用累计样本数和同种子独立评估比较结果。
- CUDA 混采在支持限额查询的原生 PyTorch 分配器上，为其他分配器留出整卡 20%（最多 5 GiB），保留已有的更低限额。该限制仅约束 PyTorch，不保证整卡占用上限。轮末空闲显存低于 2 GiB（下一轮换图前为 3 GiB）且有闲置缓存时尝试释放。日志 `torch_limit_mib`、`torch_cache_trim` 和 `device_free_before_trim_mib`、`device_free_after_trim_mib` 记录限额和释放效果。持续低水位时再减小环境数。
- 混采训练每卡常驻一个物理场景，换图时原位刷新玩具几何、接触编号和教师地形，重置回合、相机与学生记忆。物理求解器、物理图、学生模型和优化器保持常驻。换图时核对教师和标签图输出，必要时重捕获教师规划图。
- 终端和 `progress.json` 会区分实时完成轮次、已保存轮次和换图阶段。跨布局时检查每卡 PID 不变，`metrics.jsonl` 中 `resident_mix` 为真且 `physics_ticks` 连续增加。某卡异常会记录退出码，另一卡继续。入口不会循环重启。

### 从冻结教师新建两组学生

在任一 Mix 分支内执行一次即可，`pair` 会显式指定 A 和 B。两张卡使用同一份教师文件、随机种子、地图序列、环境数和采样长度。教师的步态、几何、航点设置随存档载入，训练前检查轮次、玩具数和 SHA256。训练目录必须是新路径。

```bash
: "${TROT_PT:?冻结教师文件}"
OUT="$PWD/runs/mix-$(date +%Y%m%d-%H%M%S)"
mesh=()
if [[ -n "${T1_MESHDIR:-}" ]]; then mesh=(--robot-mesh-dir "$T1_MESHDIR"); fi
bash distill.sh pair --gpus 3 5 --teacher "$TROT_PT" --teacher-iteration 22408 \
  --teacher-toys 80 --seed 31517 --until 10000 --target-gib 20 --out "$OUT" "${mesh[@]}" --start
```

- 第一张卡运行 A，第二张卡运行 B。脚本根据 `nvidia-smi` 的物理卡号查 UUID，只在这两张空闲卡上手动启动。若集群只提供受限容器，请先确认容器内卡号。默认使用场景网格，提供 `T1_MESHDIR` 后增加机器人肢体遮挡。两组都使用 V25 和按深度帧更新时间读取的 FMN。
- 默认跳过测速，每张卡直接使用 2048 环境、128 步、64 环境反传微批。可用 `--num-envs` 和 `--batch-envs` 调整。去掉 `--start` 只准备新目录并打印命令。
- 仅在主动传入 `--autotune` 时才会分批启动并退出临时测速进程，按两卡吞吐选择规模。20 GiB 用于空闲显存预检与可选测速筛选，实际占用取决于场景、规模和运行时分配。
- `sizing.json` 保存各档结果、正式命令及断点恢复命令，`A.log` 和 `B.log` 为两组输出。学生和优化器只在各自目录保存。TensorBoard 可用时默认记录，同时写入 `metrics.jsonl`。

```bash
python3 tools/mixed_student_summary.py "$OUT/A" "$OUT/B" --last 500
```

单卡手动指定规模时，在相应分支执行 `CUDA_VISIBLE_DEVICES=3 bash distill.sh fresh --teacher "$TROT_PT" --teacher-iteration 22408 --teacher-toys 80 --num-envs 2048 --steps 128 --batch-envs 64 --seed 31517 --until 10000 --out "$OUT"`。可加 `--variant A` 或 `--variant B` 覆盖分支默认值。单卡入口不自动测速。

### 从已有学生派生两组对照

在 Toy **B 分支** 根目录执行。设置 `RUN` 为已有常规 Trot 学生训练目录。要求 `latest.pt` 和 `frozen_teacher.pt` 齐全，使用 `trot-precision` 或 `trot-precision-sync`、V25、4 至 80 课程及落足辅助监督。不要使用教师权重目录、PPO、已带动作修正或已混合训练的存档。

```bash
: "${RUN:?学生训练目录}"
bash distill.sh --from-run "$RUN" \
  --control-out "${RUN%/}-mix-a" --out "${RUN%/}-mix-b" --until 10000 --prepare-only
```

两条打印出的 `bash distill.sh resume --resume …` 命令各自在一个终端运行。每个终端先将 `CUDA_VISIBLE_DEVICES` 设为一张不同的空卡。可以共用 B 检出目录，或分别在 A、B 检出目录执行。不要在运行中切换分支。`--until` 指累计轮数，必须大于原存档轮次。保留原环境数、采样步长、学习率、Adam、相机资产和冻结教师。若资产换过目录，补充 `--robot-mesh-dir` 指向相同的网格文件。输出目录必须全新。

只启动一个实验时，在目标分支省去 `--control-out` 和 `--prepare-only`，指定单卡，`--out` 对应本分支的实验。原有运行保持不动。配对生成只读取一次源存档，即使原任务继续写盘，A 与 B 的 `mixed_fork.json` 也有相同的 `source_sha256`。中断后使用各自文件里的 `resume` 命令。延长累计轮数时，原退出时刻保持不变。

### 课程与判定

每张新地图抽一次玩具数量，同张图中的并行环境共享布局。以下为抽样概率，各组内等概率。物理全强度和重度 ToF 的回合占比按混采进度变化，和本张图的玩具数独立。V25 原有按控制步数的强度预热仍保留。

| 混采进度 | 4 / 8 | 12 / 16 | 24 / 32 | 48 / 64 | 80 | 全强度物理 | 重度 ToF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–30% | 30% | 35% | 20% | 10% | 5% | 25% | 30% |
| 30–60% | 15% | 25% | 30% | 20% | 10% | 50% | 50% |
| 60–100% | 5% | 15% | 25% | 35% | 20% | 75% | 70% |

从零训练 10000 轮、每轮 128 步时，前 63 轮教师实控，随后 312 轮按地图逐步减少接管。种子 31517 的前三张地图在第 1、22、43 轮开始，玩具数依次为 16、48、16。第 376、1001、3001、6001、8501 轮起，接管概率分别为 25%、15%、8%、3%、0%。实控降至零后，教师继续为学生轨迹打标签。学生动作网络不读取这些标签。

从已有学生派生时，按混采进度 0%、10%、30%、60%、85% 处，教师实控抽样概率依次为 25%、15%、8%、3%、0%。每次改变接管概率都会换图，避免旧回合跨入纯学生阶段。每个回合从头到尾只有一个控制器。两组都取消固定示范环境、旧晋级门槛及停滞时的额外接管，保留在线教师逐步标注、FK 与碰撞前加权损失。已经开始的回合在换图时重置，未完成回合不计入结果。断点续训恢复抽样计划，环境与视觉记忆按原续训规则重新初始化。

`metrics.jsonl` 中 `curriculum=mixed`，关注 `mixed_variant`、`mixed_phase`、`mixed_progress`、`mixed_layout`、`toys`、`teacher_probability` 与实测 `teacher_fraction`。按玩具数、随机域和控制器分别汇总，分母为该组结束回合数。不要把抽到低密度场地看作降级。对比时冻结相同轮次的 `student.pt`，复用同一批留出种子。分别测 4、12、24、32、48、64、80 个玩具，先看纯学生轻碰达标率和到达率，再看峰力与事件数。B 还可以用 `--ablate-plan` 关闭动作修正复测。

### 回放和测试

省略 `--toys` 和 `--seed` 时，混采学生使用存档轮次对应的地图和该阶段随机域比例。

```bash
bash distill.sh play --checkpoint "$OUT/B/student.pt" --toys 12 --seed 6001
PYTHONPATH="$PWD/student:$PWD" "${PY:-python3}" -m pytest -q student/forget_me_not/t1
```

`student/` 基于 [Forget-Me-Not 的 T1 版本](https://github.com/ChRis98Wang/forget-me-not/tree/eac8f39f0e932465fc48360ff4b188f05e9a6eb1) 提取蒸馏依赖。保留 [LICENSE](student/LICENSE) 和 [NOTICE](student/NOTICE)。本版本接入 Toy 的模型路径和训练入口，增加两种混合采样实验、恢复与测试。无需切换 FMN 仓库或额外安装其 Python 包。
