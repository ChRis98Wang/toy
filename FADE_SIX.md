# Toy 六卡实验 · 渐退蒸馏与自主落足

下载 [逐个实验的技术报告](Toy_Fade_Technical_Report.html)，用浏览器离线打开。每个实验开头有五张可放大的图，依次讲学生网络、记忆读写、风险选点、教师网络和训练梯度。每章附有实验依据、复现步骤和否证条件。执行 `python tools/fade_technical_report.py --standalone-dir /tmp/toy-fade-reports` 可另外导出六个独立 HTML。

## 六张卡各自回答什么问题

| GPU | 输出目录 | 动作与地图 | 训练问题 |
|---:|---|---|---|
| 5 | [I-legacy](docs/fade/I-legacy.html) | I 条件头，旧图 | 只延长原训练能减少碰撞吗？ |
| 3 | [I-single-lock](docs/fade/I-single-lock.html) | 单锁点，旧图 | 对照 5，去掉记忆与时序风险两路直接关节修正有帮助吗？ |
| 4 | [I-single-lock-fade](docs/fade/I-single-lock-fade.html) | 单锁点，旧图 | 对照 3，渐退模仿并改为跟踪安全自选点有帮助吗？ |
| 6 | [I-anchored](docs/fade/I-anchored.html) | I 条件头，锚定图 | 对照 5，减少历史插值能改善密集落足吗？ |
| 7 | [I-anchored-fade](docs/fade/I-anchored-fade.html) | I 条件头，锚定图 | 对照 6，同样的渐退和自主落足是否也适用于多路动作修正？ |
| 1 | [E-anchored](docs/fade/E-anchored.html) | E 独立摆腿计划头，锚定图 | 对照 E 自己的旧记录，独立计划是否值得继续？本轮没有同批 E 旧图对照。 |

五个 I 组共享第 1,800 轮的完整 I 存档。E 组使用自己的第 1,800 轮存档。保留相应冻结教师、优化器、步数、辅助头、扫掠评分、种子和 50,000 轮总预算。连续模式核验已有存档和评估，从第 1,801 轮开始采用各自的改动。4−3 和 7−6 是两个主比较，每对共同检验两个改动的组合，无法单独归因。

## 一次启动六卡

在 4004 原 Toy 仓库根目录激活原 Isaac Lab 3.1 环境。下面的 OLD 为上轮的输入目录示例。它应包含 `I/report-1800.json` 和 `E/report-1800.json`，以及各自的 manifest、source.pt、train/latest.pt、train/frozen_teacher.pt、完整日志、学生导出和逐档评估。不要指向 impact-300.csv、单个权重或正在被写入的目录。

```bash
set -euo pipefail
OLD="${OLD:-$PWD/runs/mix-i-1226}"
OUT="${OUT:-$PWD/runs/fade-direct-01}"
CODE="$(dirname "$PWD")/toy-fade-direct-01"
git fetch origin experiment/toy-distill-single-lock
git worktree add --detach "$CODE" FETCH_HEAD
bash "$CODE/tools/fade_six.sh" --continuous "$OLD" "$OUT" 6000 1 3 4 5 6 7
```

脚本读取活动环境 python3，可用 PY 指定解释器。仅在新工作树缺失私有模型时尝试从 OLD 内的原工作树链接同版 XML。若缺少某一组的 1,800 轮报告，该组延后，其余准备好的卡可先运行，脚本最终会提示未完成。GPU 在用时不抢占，不自动杀进程。研究输出与原训练分离，不覆盖原目录。可在持久终端前台运行。

要先只检查计划，在已具备相同 XML 的新工作树中执行下列命令。需要筛查失败立即暂停时，使用独立 OUT，去掉 `--continuous` 并将 `fixed-budget` 换为 `screened`，确认计划后把 `plan` 换为 `run`。不同策略的 OUT 不混用。

```bash
(cd "$CODE" && PYTHONPATH="$CODE/student:$CODE${PYTHONPATH:+:$PYTHONPATH}" "${PY:-python3}" -m tools.map_six plan \
    --suite fade --previous "$OLD" --out "$OUT" --policy fixed-budget --continuous --through 6000)
```

## 连续训练与恢复

`--continuous` 仅适用于固定预算。首次启动按上面的命令从 1,800 直跑到 6,000，追加 4,200 轮。每卡单独启动一个训练进程，2,400、3,000 轮不切换进程、不做独立评估。每 25 轮换图时滚动保存，没有单独的中途评估报告。到目标后才审计完整训练日志、复测迁移前学生和目标学生。两个模型使用相同的布局。连续训练可以减少重建和等待，代价是更晚发现性能退步。训练过程中要看数值故障和显存余量。之前 I 在 24 玩具的跌倒从 11/384 升到 20/384，原门槛未过，记录保留。

- 新训练指定目标为累计轮次，可选 2400、3000、6000、12000、24000、36000、50000。总排程始终是 50,000。渐退组在 6,000 轮归零，若想观察退出模仿后的学习，可在 6,000 轮结果出来后延长，或首次就选更长的目标。
- 在 `$OUT/<组名>/train-6000/metrics.jsonl` 查看实时日志。训练异常时使用同一提交、OLD、OUT、连续模式和原目标，指定已停的卡恢复。GPU 仍被占用时不启动。存档、日志或健康检查异常会阻断恢复。禁止手动伪造评估结果。
- 目标完成后可用相同命令和更高的目标，从上次完成的存档接着训练。旧的评估数据会校验和复用。不要混用连续与分段目录。不传 `--continuous` 保留原分段流程，届时每个中间站都会独立评估。

```bash
# 只在第 4 卡任务中断且已退出后使用
bash "$CODE/tools/fade_six.sh" --continuous "$OLD" "$OUT" 6000 4
# 如已完成 6000 轮且决定再训，同一 OUT 直达 50000
bash "$CODE/tools/fade_six.sh" --continuous "$OLD" "$OUT" 50000
```

每站评估 16、24、48、80 玩具，各 10 个布局 × 128 个环境首局。全部使用全物理和强视觉扰动。评估与 Play 只允许学生发出控制指令。学生可用 ToF、IMU、关节、相对 UWB 航点和自身历史。教师输出、绝对真值位姿、玩具几何与实际接触标签不得供策略选点或控制。仿真评估不代表已完成硬件验证。

训练按 25 轮一图、12 图一周期交替使用 75% 全物理与 70% 强视觉、100% 全物理与 100% 强视觉。保留 deploy、V25 满强度进度、额外传感器扰动、载荷与时延。新增 4,200 轮覆盖 14 个周期。不能单挑容易地图决定晋级。

## 怎么读结果

打开 `$OUT/index.html`，每个实验另有独立 `index.html`、记录最近 600 轮落点诊断的 `landing.csv`、逐站报告、训练日志及逐布局评估。可执行 `(cd "$CODE" && python3 -m tools.map_six report --suite fade --out "$OUT")` 重新生成汇总。先看各组 24 玩具跌倒、48 与 80 玩具的碰撞/净米、平均峰力、后轮重碰、轻碰达标率、到达率和速度。若靠减速、摔倒或少走路换来少碰，不视为改进。

- 训练分组与监督强度独立。第 1,501 轮起教师实控为零，确定性学生约 40%，探索学生约 60%。只有探索样本更新 PPO。教师仍在学生到访的状态上打标。
- 只有 4 和 7 号启用 `fade_distill=student_lock_v1`。全局轮次 500、1,500、3,000、6,000 上 `imitation_scale` 依次为 1、0.5、0.1、0，区间线性变化。第 1,801 轮约 0.42，第 2,400 轮为 0.26。恢复不会重置。关节角、增量、教师 FK、计划头和教师候选排序同时渐退。风险、候选几何安全、地形、落足支持、里程计、实际碰撞与 PPO 不随模仿退场。原始分项仍记录，倍率归零后不再给教师目标反传梯度。
- 两组渐退从分叉开始，将学生起摆时锁定的可见安全点 S 作为落地参照。训练端用当时的世界位姿固定 S。实际首次支撑为 A，教师计划为 T。用 A−S 做 PPO 落地扣分和延迟校正，计划触地时的指令 FK 也对 S。已经提前着地的脚不会在预定触地时被二次拉回。选到可见危险点一次扣 0.08/腿，无观测则无自选点目标，不回填 T。实际碰撞与重碰仍按原计划扣分。
- 六组同口径记录 `student_landing_*` 的起摆、可见安全、危险、未知与落地次数。检查 `landing_paired_count` 及同一批首次支撑上的 `landing_paired_as_cm`、`landing_paired_at_cm`、`landing_paired_st_cm`。A−S 小且 S−T 大才可能代表学生执行了不同的点，还要同时见到真实冲击下降。覆盖变低时先排查缺失样本。训练记录含确定性和探索学生，不替代独立评估。

## 单独分叉调试

下列用法适合独立短测，不代替六卡配对审计。SRC 必须是暂停在完整布局边界的原 I 训练 latest.pt，使用同版机器人和原训练的网格参数。每条命令使用独立目录和空闲卡。

```bash
cd "$CODE"
: "${SRC:?请指定 I 训练存档 latest.pt 的绝对路径}"
SHA="$(sha256sum "$SRC" | cut -d' ' -f1)"
geom=()
if [[ -n "${MESH:-}" ]]; then geom=(--robot-mesh-dir "$MESH"); fi
# 两条命令按需选一
CUDA_VISIBLE_DEVICES=4 bash distill.sh single-lock "$SRC" --out "$PWD/runs/sl-fade" \
    --fade-distill --source-sha256 "$SHA" --extra-iters 100 "${geom[@]}"
CUDA_VISIBLE_DEVICES=7 "${PY:-python3}" -m tools.fork_risk_map "$SRC" --out "$PWD/runs/ia-fade" \
    --map-mode anchored --fade-distill --run --source-sha256 "$SHA" --extra-iters 100 "${geom[@]}"
```

## 每轮耗时和显存

六卡各自独立训练。每张卡一轮收集 1,024 个环境 × 128 个控制步，共 131,072 个状态转移。每步包含 5 个物理子步，合计 640 次批量物理推进。每次遍历将 1,024 条轨迹分成 32 个微批，若完成两遍 PPO 就需要 64 次微批前向和反向计算。教师实控为零时仍要计算监督标签，评估只使用学生动作。

从这个版本的工作树分析已在运行的旧日志也可以。把 OUT 设为对应实验父目录，切勿改动在跑任务的代码、清单或权重。

```bash
python -m tools.iteration_profile "$OUT/I-anchored/train-6000" --last 100
# 若要逐卡查看
for log in "$OUT"/*/train-6000/metrics.jsonl; do
    test -s "$log" || continue
    echo "$log"
    python -m tools.iteration_profile "$log" --last 100
done
```

- 查看近 100 轮的 PPO KL 早停次数与占比、实际更新轮数中位数及最后一次回放的近似 KL 中位数。只统计有 PPO 样本且记录了相应字段的轮次。最后一次回放可能被拒绝，不能用这个 KL 代替实际更新次数。读取日志不会触发评估。
- 工具只统计同一进程连续轮次。新版用下一轮开头补齐前一轮的保存、日志、缓存整理等尾部时间。最后一行和缺少该字段的历史行只计到更新结束。无换图轮次的耗时单列为 `without_layout_s`。显存区分整卡采样值与 PyTorch 峰值。
- 快速 CUDA 训练默认首轮及每 53 轮细分相机、学生、教师、环境、帧打包、风险标签、候选标签和落地统计，避免总与 25 轮换图同步。子项只在采样轮有值，不能再次加到 `sample_s`。设备流区间包含主机等待，不能当作单个核函数的耗时。直接调用训练入口时可设置 `--profile-every 0` 关闭。
- 里程计在有多条回合边界时可以把真实轨迹片段合并成一次 GRU 调用。启动时用独立随机数和模拟重置比较前向和反向结果，五次交替计时的中位数快过 10% 才选择合并。CPU 保持原实现。直接训练可用 `--dense-odometry` 强制原路径。这个局部测速不代表整轮提速。
- 新版本请使用独立工作树和全新 OUT，沿用相同的第 1,800 轮源存档。先用空闲卡跑一组，核对相同卡、相同档位与种子、相同随机域、相同 PPO 更新次数的连续 100 轮。比较整轮中位数、P95、吞吐、剩余显存、重置和碰撞指标。保留换图与保存耗时，单独看启动预热。禁止为提速降低物理或视觉随机域、减少回合、缩短控制时域或关闭数值检查。
