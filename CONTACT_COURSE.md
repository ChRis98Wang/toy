# T1 四拍猫步碰撞后继续行走课程

在 `experiment/cat-gait` 或 `experiment/cat-precision` 分支运行。默认启用[精准落地猫步](CAT_GAIT.md) `cat-smooth`。保留四拍步序和 `stable-progress` 基础奖励，周期频率 0.86 Hz，支撑占比 79.3%。每足用 9×9 高程点，间距 2.5 cm。摆腿可以从玩具上方经过，落地时避开玩具，持续承重时仍有较小的重叠代价。每 4 ms 检查一次接触，任一机器人部位与玩具的单点三维力模长超过 0.5 N 就计入统计和惩罚，继续执行下一步。到达终点、跌倒、出界、显式引导无合法目标或超时仍结束回合。训练使用[世界坐标 IK 参考与五维终点指令](README.md#世界坐标落足与五维终点指令)。策略只输出补偿，不再拟合 Teacher 动作标签。无解时该腿退回名义步态参考加补偿。

## 启动

先按 [安装说明](START_HERE.md) 准备环境和本地资产。请在独立目录使用新版本，保留原实验的代码、输出和权重。确认 GPU 和训练预算后手动启动。以下示例以 24 小时为上限，默认 512 个环境、40 步真实采样、关闭 DR。BPTT 固定展开 32 步，WM 监督窗口最多 8 步，想象轨迹每批 2048 条。原有坏触地梯度截断仍保留。

在已更新的猫步分支仓库根目录执行以下两条命令之一。第一条从头训练，第二条用匹配的精准猫步权重初始化。请先用 `git branch --show-current` 核对分支名，因为 main 也有同名的小跑脚本。

```bash
bash tools/contact_course.sh 86400
bash tools/contact_course.sh 86400 /path/to/cat-smooth/latest.pt
```

启动脚本接受 1 到 86400 的整数秒数，可以用 `NUM_ENVS=64` 或 `DEVICE=cuda:1` 覆盖默认设置。输出写入新建的 `runs/cat-contact-*` 目录。首次编译和最后一次完整更新会占用额外时间。建议先在较少的环境中验证显存。

脚本的第二个参数自动传入 `--init-from`。存档须有 `learner.action_contract = world_ik_v1` 和 56 维本体与指令。仅迁移兼容的 396 维 `cat-smooth` Actor、1024 宽 WM 和 FPM，步态、阻尼、DR 配置须一致。重建 Critic 和优化器，课程从 16 个玩具开始。小跑权重和旧版 394、170 或 154 维策略不能用来初始化这套课程。不要用旧 strict 权重直接 `--resume`。原实验需要用对应的旧版代码续训。

同版继续课程断点可按下面的方式恢复，保留原预算、布局进度、晋级记录和已完成回合的汇总。重建仿真环境时，未结束的回合不计入统计。示例适用于脚本启动的 86400 秒实验。

```bash
.venv/bin/python -m tools.strict_timed --device cuda:0 --num-envs 512 --rollout 40 \
  --gait cat-smooth --continue-on-contact --reward-profile stable-progress --dr-profile off --limit-n 0.5 \
  --budget 86400 --seconds 86400 --resume /path/to/cat-contact-run/latest.pt \
  --out "runs/cat-contact-resume-$(date +%Y%m%d-%H%M%S)"
```

## 如何升降级

按 16 → 32 → 64 → 96 → 112 个玩具分级。全部从起跑线开始，两个初始相位随机。每个布局至少运行 600 秒且完成至少 32 个回合才换种子。连续两个布局均满足以下两项才升级。

- 所有结束的回合中至少 65% 到达终点。
- 所有结束的回合中至少 50% 到达终点，且碰撞不超过 2 次、回合峰值不超过 60 N。零碰撞到达也满足此项。

连续两个布局的到达率都低于 25% 就降一级。其余情况维持难度并换布局。60 N 和 2 次是首版晋级参数，超过这些值仍能继续行走，仍然扣分。训练时绝不以站在原地的零碰撞回合晋级。

## 如何计次和扣分

同一个玩具同时碰到多个部位或接触点，只记一次。连续 5 个物理子步（20 ms）都未超限后再次接触才记下一次。两个玩具同时碰到则各计一次。回合内的累计碰撞扣分如下，按每步新增量扣除。

```text
w × [2.5 × 碰撞次数 + 1.5 × Σ log(1 + 每次峰值力 / 20 N)
     + 20 × 接触秒数 + 0.1 × 冲量估计值(N·s)]
```

只在事件峰值升高时补扣增量。实际超限时长按所有玩具的时间并集计算。冲量估计值按每件玩具在每个子步的最大超限单点力模长积分后相加。20 ms 去抖等待不计入接触时间或冲量。计时课程在前 20% 预算里把 w 从 0.35 线性提高到 1，随后维持全额。固定场景的 `tools.strict train --gait cat-smooth --start-line-only --continue-on-contact` 直接使用全额。

真实接触代价进入 Critic 的真实回报。Actor 在想象轨迹中用各部位扫过的玩具间隙和 WM 预测的对应部位平均力计算可微近似。想象代价不等于求解器测得的峰值力，也不会写入真实碰撞统计。

## 查看结果

核对 `gait=cat-smooth`、`reward_profile=stable-progress`、`continue_on_contact=true` 和初始阶段 `stage=continue-16`。每次更新写入 `metrics.jsonl`。每个完成的回合在 `episodes.jsonl` 占一行，跨 40 步采样窗口累计。尚未完成回合时，回合均值为 null。计时训练的每个 `part-*.zip` 只含上次打包后新增的日志行。

| 关注的问题 | 指标 |
| --- | --- |
| 场内落足精度、几何重叠、实测落地碰撞 | `field_precise_1cm_rate`、`field_landing_overlap_rate`、`field_toy_rate` |
| 前脚承重滑动速度和落足避障代价 | `stance_slip_mps`、`landing_toy_cost` |
| 能否走完，是否无碰撞走完 | `block_goal_rate`、`block_clean_goal_rate` |
| 满足次数和力限制并到达的比例 | `block_gentle_goal_rate` |
| 当前布局平均每回合碰几次，每米净前进碰几次 | `block_mean_toy_events`、`block_events_per_net_m` |
| 当前布局各回合峰值力的均值，含零接触回合 | `block_mean_peak_force_n` |
| 本轮结束的回合中，按事件平均的峰值力 | `episode_mean_event_peak_n` |
| 单回合碰了谁，碰了几次 | `toy_ids`、`unique_toys`、`toy_events` |
| 单回合接触强度 | `peak_toy_force_n`、`mean_event_peak_n`、`toy_contact_s`、`toy_impulse_ns` |
| 单回合结果 | `dx_m`、`steps`、`reason`、`clean_goal`、`contact_goal` |

`toy_terminations` 在继续模式下恒为 0。`toy_contact_steps` 统计发生接触的控制步数。判断改进需同时看完成率、每米碰撞次数、事件峰值力和接触时长，避免把少走、慢走或一次长时间拖碰误判为改进。

## 同条件配对评估

旧、新权重用同一批未参与训练的种子、相位、步数和力阈值。先测 16 件玩具，再逐级增加。旧猫步和精准猫步的步态参数不同，需分别运行，省略 `--gait` 自动读取存档。每个权重分别统计整程碰撞和原来的首碰终止。比较碰撞次数与力时，在同一个继续模式下比较两个权重。

```bash
OLD=/path/to/old-cat/latest.pt
NEW=/path/to/cat-contact-run/latest.pt
PAIR="runs/cat-contact-eval-$(date +%Y%m%d-%H%M%S)"
COMMON=(--device cpu --toys 16 --limit-n 0.5 --dr-profile off --seeds 101 102 103 --steps 900 --no-trace)
for label in old new; do
  pt="$OLD"
  if [[ "$label" == new ]]; then pt="$NEW"; fi
  .venv/bin/python -m tools.strict eval "${COMMON[@]}" --checkpoint "$pt" \
    --continue-on-contact --output "$PAIR-$label-full.jsonl"
  .venv/bin/python -m tools.strict eval "${COMMON[@]}" --checkpoint "$pt" --output "$PAIR-$label-strict.jsonl"
done
```

查看各自的 `*-summary.json`，按 `controller_index` 区分同名权重。继续模式的带碰撞到达单独列为 `contact_goal`，不会计入无碰撞到达。猫步仍报告 `three_plus_rate` 和 `swing_unloaded_rate`，分别检查三腿及以上承重占比与摆腿卸载情况。
