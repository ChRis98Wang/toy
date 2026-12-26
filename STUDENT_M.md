# M 单卡实验 · 足端信息能否帮助学生用好历史深度

在 [Mix H 预热课程](STUDENT_H.md) 上只训练一份新学生。随后固定权重，分别屏蔽长期槽、足端信息或风险修正，在同一批未训练布局上比较纯学生成绩。目标是让后轮经过已经离开 ToF 视野的玩具时少发生重碰，同时保住到达率。

## 已有 800 轮存档时补齐消融

在更新后的本分支和原 Python 环境中运行，使用原实验的私有 XML 和相同网格配置。OLD_M 指向同时含有 `probe-000800.pt` 和 `probes/` 的旧输出目录。无需重训。新目录会在每个探针完成后更新 `memory.csv`。

```bash
: "${OLD_M:?请设置 M 原输出目录的绝对路径}"
NEW_M="${OLD_M}-eval-$(date +%Y%m%d-%H%M%S)"
bash distill.sh memory-m --checkpoint "$OLD_M/probe-000800.pt" --reuse-from "$OLD_M" \
  --out "$NEW_M" --densities 4 12 --layouts 3
```

默认只复用摘要、种子、几何和评估条件匹配且两个预测窗口完整的报告。旧完整模型结果若缺少 40 ms 预测，将重新评估该组。若只需保留已有到达与接触统计，可加 `--keep-missing-40ms`，缺失列留空并标记 `forecast_40ms_complete=False`，不会用 120 ms 预测替代。两个密度共 14 组，若仅有 4 玩具 full 一组可复用，剩余 13 组会实际评估。需要全部新诊断时去掉 `--reuse-from`，在新目录完整评估。

## 本机启动

从已有 Toy 检出目录操作。先在有 Isaac Lab 3.1 的 Python 环境中设置 `TEACHER`，指向本机已保存的 Trot Precision 第 22408 轮、80 玩具冻结权重的绝对路径。可复用原实验目录中的 `frozen_teacher.pt`。训练会检查教师轮次、玩具数、步态、形状和航点设置，复制一份到新目录。学生从零初始化。旧 H 或 B/C/D 学生的权重尺寸与 M 不兼容。

```bash
: "${TEACHER:?请指定本机冻结的 Trot Precision 22408 教师}"
test -s "$TEACHER" && test -s assets/t1.xml || exit 1
git fetch origin refs/heads/experiment/toy-distill-memory-m || exit 1
git worktree add --detach ../toy-memory-m FETCH_HEAD || exit 1
cp -n assets/t1.xml ../toy-memory-m/assets/ || exit 1
cd ../toy-memory-m || exit 1
export CUDA_VISIBLE_DEVICES=0
export OUT="runs/memory-m-$(date +%Y%m%d-%H%M%S)"
bash distill.sh memory-m --teacher "$TEACHER" --out "$OUT"
```

已有该分支时只需进入独立目录，从 `export CUDA_VISIBLE_DEVICES` 开始执行。可用 `PY` 指定解释器的绝对路径。原实验启用了机器人自身遮挡时，请把同一目录的绝对路径设置为 `T1_MESH_DIR`。在命令结尾加 `--dry-run` 可检查参数，不加载模型或启动训练。

默认 1024 个环境、128 步、按 32 环境分批回放。保持 H 的物理 deploy、视觉 V25 和航点时序随机化。前 300 轮感知预热，301 轮开始动作模仿，前 400 轮由教师整回合控制。前 800 轮练 4 玩具，每 25 轮更新摆法。教师实控的计划概率到 800 轮降至 30%，2000 轮降至 10%，已毕业档位为 0。教师持续给学生访问到的状态标注动作。

默认按 50000 轮计划运行到第 2000 轮并停止更新，随即在同一进程串行评估。加 `--stop-after 800` 可提前做第一次检查。显存紧张可以先将 `--batch-envs` 改成 16。训练状态、优化器与进度保存在 `latest.pt`，评估快照为 `probe-000800.pt` 和到达 2000 轮时的 `probe-002000.pt`。请观察换场及进入自主控制后的整卡峰值。

只复测某一快照，增加布局数和密度，输出写到新目录。

```bash
bash distill.sh memory-m --checkpoint "$OUT/probe-002000.pt" --densities 4 12 24 --layouts 5
```

决定继续后，可恢复原训练计划。以下参数对应默认的 1024 环境训练。普通 resume 入口不会自动运行消融评估。

```bash
mesh=()
if [[ -n "${T1_MESH_DIR:-}" ]]; then mesh=(--robot-mesh-dir "$T1_MESH_DIR"); fi
bash distill.sh resume --resume "$OUT/latest.pt" --preset trot-precision-sync \
  --fast-distill --num-envs 1024 --steps 128 --batch-envs 32 --seed 31517 "${mesh[@]}"
```

## 学生可用的信息

| 项目 | M 的处理 |
|---|---|
| Transformer-XL | 隐藏宽度 192，6 头、4 层，前馈宽度 512。接收新 ToF 帧时写入。 |
| 时间记忆 | 16 个近期槽覆盖约 1.6 秒的 10 Hz 帧，16 个长期槽按注意力和存放时间替换。进入长期区后每多留 8 帧，替换比较时的保留分数减半。 |
| 空间记忆 | 沿用 24 帧、每帧最多 16 个深度证据点。用里程计对齐，每条腿分别读附近的支撑和凸起证据。 |
| 足端查询 | 每 20 ms 由 12 个关节角、角速度和 IMU 重力方向求四腿名义足底位置与关节运动引起的速度。每腿一个查询，结合本体、航点和深度曝光年龄，读取当前有效的全部时间槽。 |
| 碰撞概率 | 各腿结合自己的查询结果、名义足端、周围深度证据与拟发指令，预测未来 40 ms 和 120 ms 接触玩具及重碰概率。以概率加权每腿动作修正，每关节该项最多 0.05 rad，再执行总关节限位。 |

后轮足底用轮心沿重力方向偏移名义半径估计。速度是机身姿态固定时的关节运动分量，无法直接测出触地点、轮胎滑移或接触力。部署控制器继续只接收带时间戳的 ToF 深度、IMU、关节反馈与 UWB 航点。仿真力、地图、教师计划均限训练标签或评估。训练和仿真测试通过后仍需独立硬件验证。

两段预测从本次动作执行后的第一个物理采样区间开始，覆盖 2 步和 6 步。每腿取区间最大玩具接触力，超过 0.5 N 记接触，超过 60 N 记重碰。远窗先预测接触和接触条件下重碰概率，再按远窗严重度预测近窗结果。这样近窗概率不会高于远窗，重碰概率不会高于接触概率。动作修正区分先轻后重、始终轻碰、早期重碰和两种仅后段接触。预测监督只使用完整的自主窗口，允许终止步，屏蔽跨重置、教师接管和未收全的尾段。预测概率进入修正分支前停止梯度。控制器每次 step 后可读取 `near_probabilities()` 与 `risk_probabilities()`，按 FL、FR、RL、RR 返回两列接触和重碰概率。

## 如何判断记忆是否有用

默认 4 和 12 玩具，每档 3 个固定布局，从种子 790001 起，每布局取 128 个环境的首回合。全强度物理、全强度 V25、18 秒、无教师接管。7 个条件均由同一存档从重置开始跑。校验策略摘要、种子、回合数、随机域和数值故障后逐项写入 `memory.csv`。每个布局的详情见 `probes/<玩具数>/<条件>/evaluation.json`。

| 条件 | 改动 |
|---|---|
| full | 完整 M |
| recent | 屏蔽长期槽，仅留近期 16 槽 |
| latest | 时间记忆只留最新一帧，空间证据、里程计和上一动作仍在 |
| no-query | 关闭 50 Hz 四腿时间查询，保留相机更新时的 Transformer 读出 |
| no-sole | 显式足端位置和速度置零，仍有正常关节与 IMU 反馈 |
| latest-spatial | 空间记忆只读最新一次有效写入，时间记忆照常 |
| no-risk-correction | 关闭概率加权的关节修正，仍保留候选落点风险排序 |

先看同档 `full_minus_probe_gentle_pp`、`probe_minus_full_events`、`probe_minus_full_peak_n`，正值表示完整模型在该指标更好。轻碰达标需要到达、事件不超过 2 次、单回合峰力不超过 60 N。结合到达率、实际触地误差和触地覆盖率判断。若只在少数布局有效，先增加种子复测。

检查 `hard_40_brier` 和 `hard_120_brier` 是否低于对应 `constant`。这里仅看前一步无接触的腿，常数基准用同一组样本的重碰率。JSON 中 `previously_clear.hard_by_leg` 分列前足、后轮的实测率、预测率和 Brier。看风险是否改善实际控制还要对照 no-risk-correction。

训练日志的 `m_long_attention`、`m_rear_long_attention`、`m_prior_attention` 和 `m_long_writes_per_tick` 记录长期注意力占比、后轮长期占比、除最新帧以外的注意力占比和长期写入频率。注意力高只能说明读取很多。关掉长期槽后若轻碰、事件、峰力均无稳定变化，保留这些槽的收益尚未得到验证。单个模型屏蔽输入可测依赖性，无法单独证明小网络优于大网络。
