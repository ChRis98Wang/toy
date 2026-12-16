# T1 玩具碰撞概率实验

实验分支 `experiment/toy-collision-risk` 基于 `main` 的 `820bb50`。对照组和实验组都使用 `trot-clearance`、相同的对角步和世界坐标 IK 参考。普通训练默认关闭概率模型。所有实验只在仿真中进行。

## 9×9 精准落足

三个模式都使用相同的 Trot 步态、9×9 局部扫描、落地奖励和锁定落足点。每足视野仍为 20 cm × 20 cm，点距 2.5 cm。选点硬筛前脚圆盘、后轮整幅矩形和 2 mm 余量，并检查三维 IK 可达性。起摆时选定合法落点，在世界坐标中保持到计划着地后 80 ms。允许抬脚从玩具上方跨过，摆腿经过的玩具可额外触发最多 45 mm 抬升指令。落地时比较足底或后轮轮缘与玩具边界的水平间隙，期望间隙为 12 mm。水平间隙代价按新增承重加持续承重的 10% 加权，脚悬空时为零。保护脚和机身免于实际擦碰的三维间隙项仍生效。

新训练使用[五维终点指令和世界坐标 IK 参考](README.md#世界坐标落足与五维终点指令)。Actor 输入 396 维，Critic 输入 453 维，FPM 输入 56 维。训练取消 Teacher 动作监督，Actor 输出 12 维关节补偿。WM 窗口 8 步，每批 2048 条想象轨迹，BPTT 固定 32 步。旧 154 和 394 维存档只用于回放和评估。新结构需要从头训练。回归检查使用 `tests/test_landing_bptt.py` 验证末步落地惩罚向首步动作传导、概率折扣及事件截断。训练日志中关注 `field_precise_1cm_rate`、`field_landing_overlap_rate`、`field_toy_rate` 和 `stance_slip_mps`。实测碰撞和到达情况由独立回合评估。

手动启动首碰终止课程时，先确定总预算。脚本默认为 expected，指定 shadow 或 off 可做同参数对照。

```bash
read -r -p '训练预算秒数（1 至 86400） ' BUDGET
bash tools/risk_timed.sh "$BUDGET" expected
```

## 一条命令复现

在已配置好本地虚拟环境和授权模型的服务器上，从干净的 Toy 仓库切换到本分支。也可以单独建立工作树，保留正在训练的主线目录。

```bash
ROOT="$(pwd -P)"
git fetch origin experiment/toy-collision-risk
git worktree add --detach ../toy-risk FETCH_HEAD
cd ../toy-risk
ln -s "$ROOT/.venv" .venv
ln -s "$ROOT/assets/t1.xml" assets/t1.xml
./tools/local.sh test
bash tools/risk_ab.sh
```

脚本只跑 CPU，自动在 `runs` 下创建新目录。若只验证入口，用 `bash tools/risk_ab.sh smoke`，每组训练一轮、评估四步。烟测无法验证概率校准或控制性能。

| 训练选项 | 拟合概率模型 | 修改想象回报 | 目的 |
| --- | --- | --- | --- |
| `--toy-risk off` | 否 | 否 | 原始 TGI 对照 |
| `--toy-risk shadow` | 是 | 否 | 检查概率预测及训练隔离 |
| `--toy-risk expected` | 是 | 是 | 测量概率加权对控制的影响 |

完整脚本固定 16 个玩具、起点、布局种子 7、关闭随机化、0.5 N 阈值。每组从头训练 24 轮，每轮 16 个环境各 40 步，共 15,360 个控制步。脚本检查 `off` 与 `shadow` 的 Actor、Critic、WM、FPM 权重与归一化统计量完全一致。

- `pair.jsonl` 和 `pair-summary.json` 是策略比较依据。每个密度 16、64 分别用种子 101–105、相位 0 和 0.5，每回合最多 900 步。按 `checkpoint_index` 0、1、2 分别识别三组。先看无碰撞到达、碰撞、跌倒、无解、超时，再看平均位移和总位移除以总时长。速度下降和原地停留都可能减少碰撞次数。
- `shadow-16.json` 和 `expected-16.json` 用各自策略检查逐步概率。它们独立启动两路仿真，轨迹可能与多路配对评估有数值差异。不同策略看到的样本也不同。
- `ref-shadow.json` 和 `ref-expected.json` 固定为零残差 Trot，64 玩具、种子 201–210、双相位。这样可以在相同参考轨迹上比较不同模型的预测。该组只用于校准诊断，不能代替策略通关率。

## 算法

每个 20 ms 控制步只记一个二元标签。若任意一个 4 ms 子步内单次机器人与玩具接触的三维力模长超过阈值，标签为 1。落足无解、地面承重、超时和跌倒本身都不构成碰撞标签。采样先保存终止步及其后继状态，再复位。

从相邻状态间的扫掠近似取得前脚、前小腿和其余部位三组最小间隙，记为 `g[i]`，单位米。6 个可训练标量把间隙映射为本步碰撞概率。

```text
scale[i] = 0.5 + sigmoid(raw_scale[i])
p = sigmoid(logsumexp(bias[i] - scale[i] * g[i] / 0.010))
```

每轮按原始样本比例最小化二元交叉熵，Adam 学习率 0.01。每个间隙增大时预测风险不会升高。三组输入只对应一个联合概率。真实轨迹用仿真后继拟合，想象轨迹用世界模型后继计算。推理时 Actor 读取含五维指令的 56 维本体观测、324 维高度、8 维预测落点和 8 维目标相对预测落点的偏移。概率模型仅用于训练和校准。

`expected` 使用较少一类的累计样本数 `n` 做预热。实验初值为 `mix = clamp((n - 16) / 48, 0, 1)`。两类都达到 64 个样本后使用完整预测。空场概率为零，空场不参与拟合。预热只说明见过样本，无法保证校准。在大批量训练时，预热可能很快结束。

```text
h = mix * p
r_bar = (1 - h) * r_normal + h * r_collision
G[t] = r_bar + gamma * (1 - done) * (1 - h) * (V[next] if event else G[t+1])
```

碰撞分支移除存活、前进、时钟和到达奖励。同一步若已跌倒或出界，失败成本只算一次。事件截断仍从当前步后继状态取 Critic 值。想象 Critic 的 λ 回报使用相同的折扣，各步损失按到达该步之前的生存概率加权。真实轨迹保留求解器给出的奖励和终止信号，不再乘概率折扣。Actor 更新时概率模型参数冻结，梯度经间隙和世界模型传回动作。

## 单独试跑与检查

以下命令沿用固定场地配置。训练可用 `tools.strict train` 或[按无碰撞到达率升降级](START_HERE.md#首碰终止课程如何升降级)的 `tools.strict_timed`。两种入口都支持上表选项。续训存档要求 `learner.action_contract = world_ik_v1`、56 维本体与指令，且模式、阈值及奖励版本匹配，成功率课程另检查源码、runner 和预算。跨组比较请新开输出目录。

```bash
OUT="runs/expected-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m tools.strict train --device cpu --toys 16 --seed 7 \
  --start-line-only --dr-profile off --limit-n 0.5 --num-envs 16 --rollout 40 \
  --iters 24 --reward-profile trot-clearance --toy-risk expected --out "$OUT"
.venv/bin/python -m tools.risk_eval --device cpu --checkpoint "$OUT/latest.pt" \
  --controller policy --toys 16 --seeds 101 102 103 104 105 --steps 900 \
  --limit-n 0.5 --output "$OUT/calibration.json"
```

训练中的 `risk_bce`、`risk_brier` 由本轮拟合前的模型和仿真间隙计算。`risk_positives`、`risk_negatives` 为累计样本数。`risk_mix` 是想象更新的混入比例。

校准报告里的 `wm` 在仿真步之前做一步预测。`oracle` 使用仿真实际后继，便于分离动力学预测误差和间隙近似误差。两者都统计未经预热缩放的原始概率。Brier 分数为预测概率与标签之差的均方，越低越好。`constant_rate_brier` 是在该样本上始终预测其碰撞率的对照。结合正例数量、概率分箱、间隙分箱和首碰部位判断误报、漏报。单步校准不能证明多步想象可靠。
