# T1 四拍猫步碰撞后继续行走课程

在 `experiment/cat-gait` 分支运行。默认启用[精准落地猫步](CAT_GAIT.md) `cat-smooth`。保留四拍步序和 `stable-progress` 基础奖励，周期频率 0.86 Hz，支撑占比 79.3%。每足用 9×9 高程点，间距 2.5 cm。摆腿可以从玩具上方经过，落地时避开玩具，持续承重时仍有较小的重叠代价。每 4 ms 检查一次接触，任一机器人部位与玩具的单点三维力模长超过 0.5 N 就计入统计和惩罚，继续执行下一步。到达终点、跌倒、出界、显式引导无合法目标或超时仍结束回合。训练使用[世界坐标 IK 参考与五维终点指令](README.md#世界坐标落足与五维终点指令)。策略只输出补偿，不再拟合 Teacher 动作标签。无解时该腿退回名义步态参考加补偿。

## 预热与轮端动力学

按 [ETH ANYmal 的预热顺序](https://github.com/leggedrobotics/terrain-grounded-imagination/blob/ac75a3233f4fcdffb9d677be9d7284fb801a7619/tgi_anymal/src/tgi_anymal/training/trainer.py#L401-L435)，同一次更新的实际采样和想象轨迹使用相同的扫描方式。保留世界坐标 IK、目标偏差和每足 9×9 高程，策略输入仍为 396 维。

| 总轮次 | 日志中的 `training_phase` | 更新的网络 | 扫描中心 |
| --- | --- | --- | --- |
| 1 至 300 | `model_warmup` | WM、FPM。冻结 Actor、Critic 及其归一化统计 | 机身航向坐标系下四个名义位置 |
| 301 至 1500 | `fixed_scan` | 加入 Actor 和 Critic | 名义位置 |
| 1501 起 | `learned_scan` | 继续联合训练 | FPM 预测落点 |

冷启动先额外采 64 步。每次预热更新拟合 WM 8 批，缓存保留当前布局最近 200 步。缓存超过 100 步且有有效落地标签时才拟合 FPM，最多 8 次。请核对 `wm_updates`、`fpm_updates`、`fpm_label_share`、`fpm_active`。第 301 轮重建计时课程的场景，清空预热回合，从 `policy_iteration=1` 开始计分。预热计入总时间预算，课程窗口和惩罚进度从策略训练开始。用 `--wm-only-iters` 和 `--fpm-bootstrap` 可修改两个总轮次边界，续训沿用存档设置。

每个后轮分别估计地面支撑，以及轮子下部、上部、前侧、后侧与玩具的接触，允许同一时刻承重并碰到台阶立面。各点共用被动轮轴转速，按接触点滑移和摩擦上限计算切向力，合力矩、阻尼和惯量决定转速变化。仿真每步从 5 个子步提取有符号的接触力、轮轴力矩和分区撞击标签。查看 `wheel_torque_mae_nm`、`wheel_speed_mae_rad_s`、`wheel_hit_brier` 时应同时检查 `wheel_toy_hit_rate_by_sector`，没有碰撞样本时低误差不能证明撞击预测准确。

## 启动

`tools/contact_course.sh` 默认使用 [`deploy` 随机域](DEPLOY_DR.md) 和 `fan` 航点。可单独设置 `DR_PROFILE=off` 或 `WAYPOINT_MODE=straight` 做对照。迁移初始化时须匹配存档的随机域。直接调用 Python 训练入口时，传入 `--dr-profile deploy --waypoint-mode fan`，并设置 `IMAGINATION_MICROBATCH=4096`，即可复现脚本的随机域、航点与分组设置。默认每轮采样 4096 条想象轨迹。

先按 [安装说明](START_HERE.md) 准备环境和本地资产。请在独立目录使用新版本，保留原实验的代码、输出和权重。确认 GPU 和训练预算后手动启动。以下示例以 24 小时为上限，默认 2048 个环境、40 步真实采样。BPTT 固定展开 32 步，WM 监督窗口最多 8 步，想象轨迹每批 4096 条。原有坏触地梯度截断仍保留。

在已更新的猫步分支仓库根目录执行以下两条命令之一。第一条从头训练，第二条用匹配的精准猫步权重初始化。请先用 `git branch --show-current` 核对分支名，因为 main 也有同名的小跑脚本。

```bash
bash tools/contact_course.sh 86400
bash tools/contact_course.sh 86400 /path/to/cat-smooth/latest.pt
```

启动脚本接受 1 到 86400 的整数秒数，可以用 `NUM_ENVS=64` 或 `DEVICE=cuda:1` 覆盖默认设置。输出写入新建的 `runs/cat-contact-*` 目录。首次编译和最后一次完整更新会占用额外时间。建议先在较少的环境中验证显存。

脚本的第二个参数自动传入 `--init-from`。存档须有 `learner.action_contract = world_ik_v1` 和 56 维本体与指令。仅迁移兼容的 396 维 `cat-smooth` Actor 和 FPM，步态、阻尼、DR 配置须一致。仅同版多接触 WM 可迁移，旧单接触 WM 会重新初始化，见 `init_wm_transferred`。重建 Critic 和优化器，课程从 16 个玩具开始。小跑权重和旧版 394、170 或 154 维策略不能用来初始化这套课程。旧版继续行走权重也可按上述要求用 `--init-from` 初始化。用 `--resume` 续训时需要与原实验匹配的源码、课程设置和预算。

同版继续课程断点可按下面的方式恢复，保留原预算、布局进度、晋级记录和已完成回合的汇总。重建仿真环境时，未结束的回合不计入统计。示例适用于脚本启动的 86400 秒实验。

```bash
IMAGINATION_MICROBATCH=4096 .venv/bin/python -m tools.strict_timed --device cuda:0 --num-envs 2048 --rollout 40 \
  --gait cat-smooth --continue-on-contact --reward-profile stable-progress --dr-profile deploy --waypoint-mode fan --limit-n 0.5 \
  --budget 86400 --seconds 86400 --resume /path/to/cat-contact-run/latest.pt \
  --out "runs/cat-contact-resume-$(date +%Y%m%d-%H%M%S)"
```

## 如何升降级

前 1000 次策略更新正常评估和晋级，低到达率和高碰撞信号只记日志，不累计降级次数。第 1001 次策略更新起恢复下述降级规则。查看 `block_demote_guard`、`block_demotion_reason` 与 `block_decision`。

`tools/contact_course.sh` 和新开的 `tools.strict_timed --continue-on-contact` 默认用 `progressive`。从 16 件开始，每个布局至少运行 600 秒且完成至少 32 个回合。每个布局都从起跑线开始，起始相位随机取 0 或 0.5。**连续两个布局达标才升一级**。统计分母为所有已结束回合，包含跌倒、出界和超时。

每个布局的到达率必须至少为 65%。单个回合同时满足到达、碰撞次数 ≤ 2、峰值力 ≤ 60 N，才计为轻碰达标，零碰撞到达也计入。早期允许先达到下表中的三项条件。达到原有 50% 轻碰标准的布局仍直接通过碰撞考核。

| 当前玩具数 | 下一级 | 轻碰达标率下限 | 平均碰撞次数上限 | 各回合峰值力的均值上限 |
| --- | --- | --- | --- | --- |
| 8（恢复） | 16 | 25% | 2.0 | 160 N |
| 16 | 24 | 12% | 3.5 | 200 N |
| 24 | 32 | 18% | 3.5 | 200 N |
| 32 | 48 | 25% | 3.0 | 180 N |
| 48 | 64 | 32% | 3.0 | 180 N |
| 64 | 80 | 40% | 2.5 | 160 N |
| 80 | 96 | 45% | 2.5 | 160 N |
| 96 | 112 | 50% | — | — |
| 112 | 封顶 | 50% | — | — |

连续两个布局到达率都低于 25% 时降一级。其余未达标的情况通常保持密度并换种子。在 16 件阶段，若连续三个布局的到达率都 ≥ 65%、轻碰达标率都 < 10%，且每个布局至少满足以下一项，则先退回 8 件练习。

- 平均每回合碰撞超过 6 次。
- 平均每回合碰撞超过 4 次，且各回合峰值力的均值超过 210 N。

`block_gate_result` 显示当前最先未通过的条件，`pass` 表示当前指标达标。等 `block_decision` 从 `collect` 变为 `hold`、`promote` 或 `demote` 再判断该布局的实际结果。查看 `block_next_toys`、`block_streak` 和 `block_impact_streak` 可核对下一档和连续计数。

单独比较课程时，可在 `tools.strict_timed` 命令中指定 `--continue-on-contact --contact-course classic`。这会保留新步态奖励，恢复 16 → 32 → 64 → 96 → 112 和每档 50% 的旧门槛。同版 `--resume` 自动恢复原课程模式。

## 如何计次和扣分

同一个玩具同时碰到多个部位或接触点，只记一次。连续 5 个物理子步（20 ms）都未超限后再次接触才记下一次。两个玩具同时碰到则各计一次。回合内的累计碰撞扣分如下，按每步新增量扣除。

```text
w × [2.5 × 碰撞次数 + 1.5 × Σ log(1 + 每次峰值力 / 20 N)
     + 20 × 接触秒数 + 0.1 × 冲量估计值(N·s) + 1.2 × 有超限接触的控制步数]
```

新增的逐步接触代价单独记录为 `contact_risk_cost`。每个 20 ms 区间中只要一个子步超限就计一次，持续接触的后续区间同样计入。原有事件数、去抖和升降级统计保持独立。

风险模型用前脚、前小腿和其余部位的三组扫掠间隙，拟合该区间内任意部位超限的联合概率。训练标签用每个控制步实测的超限接触，碰撞后继续走。正负样本均超过 16 个后开始增加想象代价，均达到 64 个时使用全额预测值。Actor 更新时冻结概率模型，保留经间隙传向动作的梯度。额外代价为 `1.2 × w × risk_mix × 预测概率`，保持原折扣和终止条件。对照 `real_toy_rate`、`predicted_toy_rate`、`risk_brier` 和 `imagined_contact_risk_cost`，部署策略无需概率模型。

同一事件的峰值项只在事件峰值升高时补扣增量。实际超限时长按所有玩具的时间并集计算。冲量估计值按每件玩具在每个子步的最大超限单点力模长积分后相加。20 ms 去抖等待不计入接触时间或冲量。计时课程在前 20% 预算里把 w 从 0.35 线性提高到 1，随后维持全额。固定场景的 `tools.strict train --gait cat-smooth --start-line-only --continue-on-contact` 直接使用全额。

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
COMMON=(--device cpu --toys 16 --limit-n 0.5 --dr-profile deploy --waypoint-mode fan --seeds 101 102 103 --steps 900 --no-trace)
for label in old new; do
  pt="$OLD"
  if [[ "$label" == new ]]; then pt="$NEW"; fi
  .venv/bin/python -m tools.strict eval "${COMMON[@]}" --checkpoint "$pt" \
    --continue-on-contact --output "$PAIR-$label-full.jsonl"
  .venv/bin/python -m tools.strict eval "${COMMON[@]}" --checkpoint "$pt" --output "$PAIR-$label-strict.jsonl"
done
```

查看各自的 `*-summary.json`，按 `controller_index` 区分同名权重。继续模式的带碰撞到达单独列为 `contact_goal`，不会计入无碰撞到达。猫步仍报告 `three_plus_rate` 和 `swing_unloaded_rate`，分别检查三腿及以上承重占比与摆腿卸载情况。
