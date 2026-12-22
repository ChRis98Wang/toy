# Toy 教师分档评估

在对应教师分支的仓库根目录，用该分支训练环境的 Python 运行。准备训练时的 `assets/t1.xml` 和可信的教师权重。按机器分配只暴露一张空闲 GPU。脚本不更新权重、课程、训练输出或模型统计量。

```bash
export PT=/path/to/frozen_teacher.pt
python -m tools.eval_teacher --checkpoint "$PT" --num-envs 10 --layouts 10 \
  --levels 4 6 8 12 16 20 24 32 48 64 80 --parallel-levels 2 \
  --out "runs/eval-teacher-$(date +%s)"
```

默认就是上述 11 档。每档一个独立场景，每张地图并行 10 个环境，只记录每个环境首个完整回合。每档 10 张地图共 100 回合，默认同时评估两档，共 20 个环境。单卡显存紧张可用 `--parallel-levels 1`，需要同时跑更多档时增加该值。每个并发进程有独立的 CUDA 上下文。旧 mjlab 和 Isaac Lab 依赖版本不同，分别使用原来的解释器。Lab 的 CUDA 物理图默认开启。使用 `--device cpu --steps 5 --layouts 1` 可以检查程序入口，短测截断记为 truncated，存在截断时不报告该组成功率。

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

- `summary.csv` 按档列出到达、无碰撞到达、轻碰达标和超时率。分母为全部首回合，故障不算成功。继续模式轻碰要求到达、事件不超过 2 次且峰力不超过 60 N。首碰终止的严格任务看 goal_rate，首碰后没有后续碰撞数据。按 continue_on_contact 分开比较。
- `layouts.csv` 各布局明细。`groups.csv` 按物理全强度、起始相位、指令延迟和反馈延迟分别统计。这几组有重叠，不要相加。某些旧分支没有全部通道。
- `episodes.jsonl` 含逐回合终止原因、净位移、剩余路程、末秒速度、事件和峰力。留意 timeout_no_contact、timeout_mean_gap_m 和 timeout_last_second_mps。18 秒从 x=0 走过 3.12 m 需要世界 x 平均净速超过 0.1733 m/s。沿航向速度可能更高。先区分几厘米未过线、持续停滞和碰撞后卡住。
- `config.json` 与 `evaluation.json` 保存本次参数、固定快照的 SHA-256 和各档统计。原始权重不会写入报告。各档单独保存到 `toys-N/`。仅 FMN 同路径、900 步且未截断时生成可供学生 `--teacher-reference` 使用的 `toys-N/evaluation.json`，门槛校准要求相同教师、相同物理分布和多个布局。用于校准的种子不可再当作独立验收集。
