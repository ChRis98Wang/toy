# Toy 教师分档评估

在对应教师分支的仓库根目录，用该分支训练环境的 Python 运行。准备训练时的 `assets/t1.xml` 和可信的教师权重。按机器分配只暴露一张空闲 GPU。脚本不更新权重、课程、训练输出或模型统计量。

```bash
export PT=/path/to/frozen_teacher.pt
python -m tools.eval_teacher --checkpoint "$PT" --num-envs 10 --layouts 10 \
  --levels 4 6 8 12 16 20 24 32 48 64 80 --parallel-levels 2 \
  --out "runs/eval-teacher-$(date +%s)"
```

默认就是上述 11 档。每档一个独立场景，每张地图并行 10 个环境，只记录每个环境首个完整回合。每档 10 张地图共 100 回合，默认同时评估两档，共 20 个环境。单卡显存紧张可用 `--parallel-levels 1`，需要同时跑更多档时增加该值。每个并发进程有独立的 CUDA 上下文。旧 mjlab 和 Isaac Lab 依赖版本不同，分别使用原来的解释器。Lab 的 CUDA 物理图默认开启。使用 `--device cpu --steps 5 --layouts 1` 可以检查程序入口，短测截断记为 truncated，存在截断时不报告该组成功率。

## 复测末航点和时限，先看精准落足

在 Toy C-DR 仓库根目录使用更新后的 FMN 蒸馏分支和同一份 `frozen_teacher.pt`。以下四组各跑 6 档、每档 10 张地图、每张 10 个环境。A 复现旧协议，B 只改末航点，C 再放宽采样扇区，D 只在 C 的基础上延长时限。正式横向比较使用 18 秒。各组都要求机身基座 x 严格超过 3.12 m，末航点前移不移动成功线。

```bash
export FMN=/path/to/forget-me-not
export PT=/path/to/old-student-run/frozen_teacher.pt
py="$FMN/.venv-t1-lab31/bin/python"
out="runs/teacher-foot-$(date +%s)"
args=(--checkpoint "$PT" --fmn-root "$FMN" --backend lab --device cuda:0
      --levels 4 12 24 32 64 80 --num-envs 10 --layouts 10 --seed 980001 --parallel-levels 2)
"$py" -m tools.eval_teacher "${args[@]}" --fan-fov-deg 60  --finish-lead-m 0    --episode-seconds 18 --out "$out/A-old"
"$py" -m tools.eval_teacher "${args[@]}" --fan-fov-deg 60  --finish-lead-m 0.15 --episode-seconds 18 --out "$out/B-lead"
"$py" -m tools.eval_teacher "${args[@]}" --fan-fov-deg 112 --finish-lead-m 0.15 --episode-seconds 18 --out "$out/C-wide"
"$py" -m tools.eval_teacher "${args[@]}" --fan-fov-deg 112 --finish-lead-m 0.15 --episode-seconds 22 --out "$out/D-time"
```

当前默认使用 C。调整 `--episode-seconds` 会改变倒计时观测和扰动调度，可选 18、20、22 秒。省略 `--steps` 才会用满对应的 900、1000、1100 步预算。若在 D 指定 `--steps 900`，尚未结束的回合只算截断。旧 mjlab 仅支持默认时限和引导配置。去掉 `--fmn-root "$FMN"` 可测原生 Lab 执行路径。

评估从存档读取 `teacher_speed` 对应的步态与频率。旧 0.20 m/s 教师直接复测即可。换用训练后的高速教师权重时保持相同的扇区、时限、物理分布和种子。先看 1 cm、5 cm 精准率和场内落足次数，其次检查踩玩具率、支撑滑移、轻碰达标率与超时。更高的速度目标不保证实际更快。只测速度会漏掉高速下的落点误差。

原生 Lab 也支持 `trot-waypoint-c-dr` 的 `trot-precision` 教师。把 `PT` 换为对应的 0.6、0.8 或 1.0 m/s 存档即可。评估按存档的 `record.adaptive_speed` 恢复自适应速度，旧存档默认关闭。核对 `summary.csv` 中的 `gait`、`adaptive_speed` 和 `teacher_speed`，并将这些训练设置与实测的 `mean_net_mps` 和 `goal_mean_net_mps` 分开看。

玩具形状默认读取存档的 `record.toy_shapes`，旧存档默认 `classic`。要对同一教师比较两种形状，可在上面的 C 组命令中分别加 `--toy-shapes classic` 和 `--toy-shapes rich`，并使用不同的输出目录。旧 mjlab 只支持 `classic`。报告和各档 FMN 校准文件 `evaluation.json` 都记录实际的 `toy_shapes`，校准须与学生的形状配置一致。

## 排查 80 玩具教师在 4 玩具蒸馏时超时

使用 Toy 的 `experiment/isaaclab-3.1-cat-c-dr` 与 FMN 的 `experiment/isaaclab-3.1-toy-distill`。选择旧蒸馏目录的 `frozen_teacher.pt`，用 FMN 的 Lab 解释器。先比较默认物理分布下两种执行路径，再固定为弱档和全强度。四组共用布局种子和每档回合数。

```bash
export FMN=/path/to/forget-me-not
export PT=/path/to/old-student-run/frozen_teacher.pt
py="$FMN/.venv-t1-lab31/bin/python"
out="runs/teacher-check-$(date +%s)"
args=(--checkpoint "$PT" --levels 4 16 64 80 --num-envs 10 --layouts 10 --seed 980001 --parallel-levels 2)
"$py" -m tools.eval_teacher "${args[@]}" --out "$out/native"
"$py" -m tools.eval_teacher "${args[@]}" --fmn-root "$FMN" --out "$out/fmn"
"$py" -m tools.eval_teacher "${args[@]}" --fmn-root "$FMN" --full-share 0 --out "$out/weak"
"$py" -m tools.eval_teacher "${args[@]}" --fmn-root "$FMN" --full-share 1 --out "$out/full"
```

`--fmn-root` 会调用蒸馏环境和冻结教师推理，重置指令延迟线用固定站姿。原生路径按步态相位初始化。两种评估都关闭策略探索。原生默认按权重选择后端和随机域，可用 `--backend lab` 或 `--backend mjlab` 指定本分支支持的运行时。`--full-share` 仅用于 deploy，0 仍保留弱扰动。不同档位相同 seed 不保证玩具位置是彼此的子集。先按同档、同 seed 和 lane 对齐，再核对相位、首个航点和物理抽样。

## 读数

- `per_foot.csv` 每档按 FL、FR、RL、RR 各列一行。`field_landings` 为该足场内触地次数，1 cm、5 cm 精准率、踩玩具率和落地重叠率均按该足所有回合的触地总次数加权。目标无效仍记入触地，但只用 `field_valid_landings` 计算落点平均误差。已观测到零次触地时次数为 0、比例为空。无有效目标时误差为空。`episodes.jsonl` 的 `per_foot` 提供每个首回合的分足读数。
- `field_precise_1cm_rate` 和 `field_precise_rate` 分别按 1 cm 和 5 cm 统计。分母是场内全部触地次数 `field_landings`，分子要求目标有效、该足未碰玩具、落足安全且平面误差达标。无落足时比例留空。`field_target_error_cm` 只对目标有效的场内触地计均值，另报 `field_toy_rate` 和 `field_landing_overlap_rate`。各档用落足次数汇总，避免短回合过度影响结果。前足支撑滑移 `stance_slip_mps` 沿用训练的逐控制步均值。
- 原生路径读取真实转移的落足标签。FMN 路径在环境复位前使用冻结教师锁定的足端计划、实际状态、五个物理子步的碰撞信号及轮底承重，复用 Toy 同一套落点判断。仅教师评估启用这项统计。
- `summary.csv` 按档列出到达、无碰撞到达、轻碰达标和超时率。分母为全部首回合，故障不算成功。继续模式轻碰要求到达、事件不超过 2 次且峰力不超过 60 N。首碰终止的严格任务看 goal_rate，首碰后没有后续碰撞数据。按 continue_on_contact 分开比较。
- `layouts.csv` 各布局明细。`groups.csv` 按物理全强度、起始相位、指令延迟和反馈延迟分别统计。这几组有重叠，不要相加。某些旧分支没有全部通道。
- `episodes.jsonl` 含逐回合终止原因、净位移、剩余路程、末秒速度、事件和峰力。留意 timeout_no_contact、timeout_mean_gap_m 和 timeout_last_second_mps。18 秒从 x=0 走过 3.12 m 需要世界 x 平均净速超过 0.1733 m/s。沿航向速度可能更高。先区分几厘米未过线、持续停滞和碰撞后卡住。
- `timeout_gap_lt_5cm` 和 `timeout_gap_lt_10cm` 分别统计距离终点不足 5 cm 和不足 10 cm 的超时次数，后者包含前者。`goal_mean_seconds` 和 `goal_mean_net_mps` 仅在成功组计算，`mean_net_mps` 覆盖全部回合。
- `config.json` 与 `evaluation.json` 保存本次参数、固定快照的 SHA-256 和各档统计。原始权重不会写入报告。各档单独保存到 `toys-N/`。仅 FMN 同路径、112°、前移 0.15 m 且使用完整回合预算、没有截断时生成学生可读的 `toys-N/evaluation.json`。校准时须匹配该档教师、物理分布和时限，使用多个布局。用于校准的种子不可再当作独立验收集。

## 实测高速能力

每个回合的 `peak_forward_500ms_mps` 是世界 X 方向连续 25 个控制步的最大平均速度。少于 0.5 秒的回合留空。汇总中的 `goal_mean_peak_forward_500ms_mps` 只对成功回合的该值求平均，结合 `goal_mean_net_mps`、到达率、`per_foot.csv` 和支撑滑移一起看。参考档位、瞬时速度和持续前速分开报告。

### 接触模型对照

教师评估默认使用存档的 `record.contact_cone`，旧存档按 `pyramidal` 处理。Isaac Lab 评估可附加 `--contact-cone elliptic`，与同步版学生的物理设置一致。比较时固定权重、布局种子、步态、时限和随机域。逐回合记录与汇总均报告训练和评估的摩擦锥类型。旧 mjlab 评估不支持覆盖。Play 的接触选项与此处的默认值不同，详见 [Lab Play](LAB_PLAY.md)。
