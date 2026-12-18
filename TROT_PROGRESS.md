# T1 对角步奖励与摆动避障实验

在 `experiment/trot-progress` 上用 `--gait trot --reward-profile trot-clearance` 开启。省略奖励参数仍使用 `stable-progress`。两组使用相同的 396 维 Actor 输入、世界模型、FPM、Critic、事件截断和回报计算。没有碰撞概率网络。时钟保持 1.65 Hz、60% 支撑占比，步态目标速度 0.20 m/s。终点与 play 中的标记保持一致。

## 精准落地与反传验证

- 两个奖励配置都在 FPM 预测点周围采 9×9 个高度，间距 2.5 cm，视野仍为 20×20 cm。策略输入由含[五维终点指令](README.md#世界坐标落足与五维终点指令)的 56 维本体观测、324 维高度、8 维预测落点和 8 维目标偏移组成。Critic 输入 453 维，FPM 输入 56 维。旧 154 或 394 维权重仅可评估。续训要求匹配的 `learner.action_contract = world_ik_v1` 存档。
- 两组使用相同的 Trot 落点排序。起摆时选出的落点在世界坐标中锁定到计划落地后 80 ms。前足圆盘、后轮整幅矩形均加 2 mm 余量并检查候选 IK 可达性。入选点对起摆位姿的梯度可以反传。
- 允许摆腿从玩具上方通过。落地时按前脚及后轮近似轮廓到玩具的水平间隙扣分，余量目标 12 mm。每脚权重为接触量的正增量加当前接触量的 10%。仿真使用二值承重，想象使用 WM 接触概率。未承重时该项为零。另约束落点误差、前脚滑移、竖直着地速度和动作变化。三维近碰和真正擦碰仍按原规则处理。
- BPTT 固定 32 步，WM 训练窗口 8 步，每批 2048 条想象轨迹。运行 `.venv/bin/python -m pytest -q tests/test_trot_bptt.py tests/test_trot_landing.py` 检查第 32 步落地扣分对第 1 步动作及策略参数的梯度，并用中心差分和第 16 步事件截断作对照。
- 评估的 `precision_1cm_rate`、`landing_overlap_rate` 和 `field_toy_rate` 以玩具区落地足次为分母，分别是安全且误差不超过 1 cm 的比例、轮廓几何重叠率、落地控制步内该足实测接触玩具的比例。还要单独查看整回合无碰撞到达率。

## 奖励与落足控制

- 每 20 ms 以 4 mm 为目标位移。稳定前进的奖励上限从 1.5 提到 1.875，保留倒退扣分。存活和时钟奖励按实际有符号位移缩放。静止拿一半，前进 4 mm 拿满，倒退 4 mm 降为零。跌倒、越界、显式引导无解或实际碰撞的失败步清零这三项。
- 在原有接近玩具的代价上增加前脚和前小腿的代价。估计间距为 20 mm 时额外扣 0.24 分，平滑上限 0.48 分。前肢在每步的 25%、50%、75%、100% 位置采样。使用高度图和球形近似估算，接触终止仍由五个 4 ms 物理子步中任一实际玩具接触力超过 0.5 N 触发。
- 前脚候选落点同时考虑落点后方 35 mm 的支撑情况。起摆时沿足底到落点的条带采样，按沿途高度确定本次贝塞尔摆动轨迹的抬脚量。空旷处为 79 mm 标称抬升，实际足高仍取决于跟踪。
- `tools.strict train` 和 `tools.strict_timed` 都在实时三维 IK 参考上叠加 12 维策略补偿，取消 Teacher 动作监督。某腿无解时回退到该腿的名义步态加补偿。额外运行 `--guidance` 可评估无策略补偿的引导器，此时无解以 `target_blocked` 结束回合。

## 服务器试跑

从已有 Toy 仓库根目录执行。保留原目录和旧实验，以下工作树只需创建一次。复用同机已获许可的简化模型和已安装 cu128 环境。

```bash
ROOT="$(pwd -P)"
git fetch origin experiment/trot-progress
git worktree add -b experiment/trot-progress ../toy-trot-progress FETCH_HEAD
cd ../toy-trot-progress
ln -s "$ROOT/assets/t1.xml" assets/t1.xml
ln -s "$ROOT/.venv" .venv
test -s assets/t1.xml && test -x .venv/bin/python
nvidia-smi
bash tools/local.sh test
```

先用固定的 16 玩具、相同起点和相同样本数验证训练与评估。旧版和新版的输出各用新目录。一轮只验证预热入口，不能用于比较奖励效果。

```bash
RUN="runs/trot-ab-$(date +%Y%m%d-%H%M%S)"
for PROFILE in stable-progress trot-clearance; do
  .venv/bin/python -m tools.strict train --device cuda:0 --gait trot \
    --reward-profile "$PROFILE" --dr-profile off --limit-n 0.5 \
    --toys 16 --seed 7 --start-line-only --num-envs 64 --rollout 40 \
    --iters 1 --out "$RUN/$PROFILE"
done
```

## 模型预热与轮端接触

默认沿用 [TGI ANYmal 的训练时序](https://github.com/leggedrobotics/terrain-grounded-imagination/blob/ac75a3233f4fcdffb9d677be9d7284fb801a7619/tgi_anymal/src/tgi_anymal/training/trainer.py)，保留本分支的世界坐标 IK、策略残差、四足 9×9 高程和首碰终止课程。

| 全局轮次 | `training_phase` | WM / FPM 每轮最多更新次数 | 策略、价值与课程 |
| --- | --- | --- | --- |
| 1–300 | `model_warmup` | 8 / 8 | 冻结 Actor、Critic 及其归一化，`bptt_steps=0`，`strict_decision=warmup` |
| 301–1500 | `fixed_scan` | 1 / 8 | 重置场景后开始更新，按 `policy_iteration` 计算奖励和降级保护，扫描中心仍固定在航向坐标系下 |
| 1501 起 | `learned_scan` | 1 / 1 | 实采和想象同时改用 FPM 预测中心，`fpm_active=true` |

首次预热额外采集 64 步，默认首轮每环境共 104 步。前 1500 轮保留同一布局最近 200 步。仅前 300 轮要求缓存超过 100 步才训练 FPM，此后新布局只要有有效标签即可更新。为避免第 1501 轮切换时放大坐标变化，固定扫描中心分量的归一化标准差下限为 5 cm。每轮用真实触地数据重算标签，忽略无效足。换布局和恢复存档都会清空短缓存，预热中恢复会重新预采，轮次沿用存档。用 `wm_updates`、`fpm_updates` 和 `fpm_label_share` 核对实际训练。计时预算包含预热时间，`policy_s` 单独记录策略训练时长。

每个后轮使用半径 7 cm、宽 3 cm 的有限圆柱，每个轮子独立计算地面支撑，以及玩具作用于轮子底部、顶部、前侧、后侧的四组接触。轮端可同时受地面支撑和障碍侧向力。各点根据滑移和摩擦上限计算切向力，共同决定被动轮轴的转速和力矩。监督信号来自每个控制步的 5 个 4 ms 物理子步，力与轮轴力矩取均值，首碰判断仍按单个子步的 0.5 N 阈值。每扇区只能表示一个等效接触点。可运行 `.venv/bin/python -m tools.wheel_probe --device cpu` 检查独立布局上的轮速、轮矩和碰撞力误差。

## 手动启动成功率课程

每轮 512 × 40 个样本，保留混合起点，按[起跑线回合的无碰撞到达率](START_HERE.md#首碰终止课程如何升降级)调整密度。人工确定总预算，单位为秒，最大 86400。新训练从 16 件起步，低密度增加 2、6、12 件，高密度增加 24、48 件。成功率门槛和首碰终止条件保持不变。

`tools/progress_timed.sh` 默认使用 [`deploy` 随机域](DEPLOY_DR.md) 和 `fan` 航点。可单独设置 `DR_PROFILE=off` 或 `WAYPOINT_MODE=straight` 做对照。迁移初始化时须匹配存档的随机域。直接调用 Python 训练入口时，传入 `--dr-profile deploy --waypoint-mode fan`，并设置 `IMAGINATION_MICROBATCH=512`，即可复现脚本的随机域、航点与分组设置。每次仍采样 2048 条想象轨迹。

在本分支工作树执行 `bash tools/progress_timed.sh 预算秒数`，脚本每次新建输出目录并从头训练。日志应显示 `gait=trot`、`reward_profile=trot-clearance` 和 `strict_course=progressive`。可用环境变量 `DEVICE`、`NUM_ENVS` 改设备和并行环境数，或用 `STRICT_COURSE=classic` 对照原档位。

下方为等价的手动命令。等预算的奖励对照只需换成 `--reward-profile stable-progress` 并更换输出目录。

```bash
read -r -p '本次课程总预算（秒） ' BUDGET
OUT="runs/trot-clearance-$(date +%Y%m%d-%H%M%S)"
IMAGINATION_MICROBATCH=512 .venv/bin/python -m tools.strict_timed --device cuda:0 --gait trot \
  --reward-profile trot-clearance --strict-course progressive --dr-profile deploy --waypoint-mode fan --limit-n 0.5 \
  --num-envs 512 --rollout 40 --seconds "$BUDGET" --budget "$BUDGET" --out "$OUT"
```

可用 `--wm-only-iters`、`--fpm-bootstrap`、`--warmup-steps`、`--warmup-wm-batches` 和 `--warmup-fpm-steps` 设置预热参数。同版续训继承这些参数。

分段运行时，`--seconds` 填本段时长，`--budget` 保持原总预算。续训用同版 `--resume "$OUT/latest.pt"`，另设全新输出目录。升级依据训练布局上的成功率。泛化能力需另用留出布局评估。

## 用实际权重验证梯度

以下命令把 32 个空场参考姿态平移到玩具边缘，沿用实际世界模型的承重概率和事件截断，分离第 32 步落地与承重代价对更早动作的梯度。只用于检查计算图。若全部轨迹提前截断，本批无法验证末步反传。

```bash
PROBE=$(mktemp -d "$OUT/probe-XXXXXXXX")
.venv/bin/python -m tools.strict eval --device cpu --gait trot --toys 0 \
  --steps 160 --seeds 101 --output "$PROBE/flat.jsonl"
.venv/bin/python -m tools.check_trot_bptt "$OUT/latest.pt" \
  --trace "$PROBE/flat-traces/toy-000-000-seed-101-lane-000.npz"
```

## 同场评估

小试权重可直接按下方命令配对。正式比较时把 A 和 B 分别设为对照组和实验组权重的实际路径。固定评估奖励为 `stable-progress`，让落点精度使用同一套目标。两个起步相位自动配对。先核对 16 玩具，再看 64 玩具。

```bash
A="$RUN/stable-progress/latest.pt"
B="$RUN/trot-clearance/latest.pt"
PAIR="runs/trot-eval-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m tools.strict eval --device cpu --gait trot \
  --checkpoint "$A" "$B" --reward-profile stable-progress --dr-profile off \
  --toys 16 64 --seeds {101..110} --steps 900 --limit-n 0.5 --output "$PAIR.jsonl"
```

- 查看 `*-summary.json` 的 `controller_mode=policy`，按 `checkpoint_index` 区分同名权重。先看 `clean_goals`、`reason_counts`、`mean_x_m` 和 `forward_mps`。速度按总位移除以总控制时长计算。首碰时间和距离只统计有首碰记录的回合。
- `front_foot_first_count`、`front_shank_first_count`、`front_foot_clock_swing_count` 区分前脚、前小腿及前脚摆动相首碰。时钟状态是命令，实测承重见 `contact_after`。对比显式引导器时分别使用两个奖励配置，加 `--guidance` 并比较 `both` 组。
- 默认 NPZ 保留 IMU、14 关节、动作和实际网络输入。新增 `toy_gap_m` 每控制步三列，依次为前脚、前小腿、其余部位各组最小估计间距，单位米。对应刚结束的区间，空场用 0.6 占位。它只用于奖励与离线诊断。只看概要可加 `--no-trace`。所有模型、轨迹和实验记录留在本地。
