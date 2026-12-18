# T1 无教师小跑和轮端世界模型的继续行走课程

`experiment/tgi-no-teacher-risk` 的继续行走对照使用 `--toy-risk off`。首碰风险实验请用 [Risk 训练命令](README.md#无教师-trot--risk)。每 4 ms 检查一次接触。任一机器人部位与玩具的单点三维力模长超过 0.5 N 就计入统计和惩罚，继续执行下一步。到达终点、跌倒、出界或超时结束回合。策略直接输出相对固定 home 的 12 维归一化动作。详见[五维指令与动作](README.md#五维终点指令与动作)。

## WM 与 FPM 预热

采用 ETH TGI ANYmal 的[预热参数](https://github.com/leggedrobotics/terrain-grounded-imagination/blob/ac75a3233f4fcdffb9d677be9d7284fb801a7619/tgi_anymal/src/tgi_anymal/training/config.py#L83-L93)和[训练顺序](https://github.com/leggedrobotics/terrain-grounded-imagination/blob/ac75a3233f4fcdffb9d677be9d7284fb801a7619/tgi_anymal/src/tgi_anymal/training/trainer.py#L401-L438)。表中是从 1 开始的总轮次，固定扫描只决定读取何处的高程，不向关节发送参考动作。

| 总轮次 | training_phase | WM 与 FPM | Actor 与 Critic | 每足 9×9 高程中心 |
| --- | --- | --- | --- | --- |
| 1–300 | `model_warmup` | WM 每轮 8 次，FPM 有标签后每轮 8 次 | 二者冻结，不做想象 | 机身航向系下固定的 T1 足位 |
| 301–1500 | `fixed_scan` | 每轮 WM 1 次，FPM 最多 8 次 | 每轮做 32 步想象并更新 | 同上 |
| 1501 起 | `learned_scan` | 按 T1 原批次每轮各至多 1 次 | 继续训练 | FPM 预测的下次触地位置 |

第一轮先采 64 个控制步，加上默认每批 40 步，每个环境共 104 步。预热时使用标准差 0.10 的独立动作噪声，约 65% 重置从经碰撞检查的场内位置出发，其余从起跑线出发。先预热 WM 和 FPM，再重建仿真，清空跨阶段的回合与缓存。正式课程从起跑线采样，恢复标准差 0.05 的相关噪声。预热的用时计入总预算，回合不参与课程升降级。学习率、碰撞权重和布局计时按预热后的时间计算。步态权重和降级保护看 `policy_iteration`，默认第 301 轮才是策略第 1 轮。

T1 适配保留 8 步 WM 窗口，每次最多 256 个起点。前两阶段保留当前布局最近 200 行真实转移，只供模型监督。只在同一回合内查找下一次触地，每只足单独判定标签有效性。预热时缓存超过 100 行才拟合 FPM。T1 每轮通常替换 40 行，因此每轮刷新标签，按最多 4096 条有效状态采样。换布局或恢复存档会重新收集缓存，不跨复位拼轨迹。想象始终从新采样的状态开始。

查看 `wm_updates`、`fpm_updates`、`fpm_label_share` 和 `fpm_active`。没有有效标签时 FPM 跳过更新，损失占位值 0 不代表预测准确。预热期 `actor_lr=0`、`bptt_steps=0`，没有策略梯度和价值损失。正式训练才检查行走速度与完成率。存档保存实际使用的扫描模式，评估、回放和导出遵循该模式。

`--resume` 继承同版存档的预热进度和参数。`--init-from` 开始新实验，重新执行预热。使用 `tools.strict_timed` 时可显式传入 `--wm-only-iters`、`--fpm-bootstrap`、`--warmup-steps`、`--warmup-wm-batches` 和 `--warmup-fpm-steps`。要对照关闭两个预热阶段，可同时传 `--wm-only-iters 0 --fpm-bootstrap 0`。脚本默认不关闭。

## 自主起步

本分支的 `tools/contact_course.sh` 默认启用自主起步，记录为 `forward_start=true`。从零训练只传预算秒数，保留旧输出目录。旧奖励断点不能通过 `--resume` 接续新版课程。首碰终止对照沿用原目标。小跑的节拍、五维终点指令和部署网络不变。

| 训练信号 | 计算方式 |
| --- | --- |
| 前进与停滞 | 世界 +X 方向每步稳定前进 4 mm 得 2.25 分，超过不再加分，反向按位移扣分。另加 `−0.16 × softplus((0.08 − v) / 0.04)`，静止约扣 0.34 分。v 是最近 15 个控制步的净位移除以实际经过时间，起步时用已有步数。 |
| 支撑与摆动 | 加 0.6 倍的摆动卸载率减支撑卸载率之差，按各组软相位权重归一，权重和分母最低为 1。四脚全承重时本项为零。支撑高度容差 3 mm，摆动高度按步态和地形用平滑 L1 误差跟踪。 |
| 向前迈步 | 单步最多 0.5 分。摆动中段根据脚相对前进机身的向前速度计分，后退不能增加得分。卸载和离地高度共同加权，高度以 6 mm 为过渡中心，承重脚无此奖励。 |
| 支撑推进 | 单步最多 0.5 分。只计算连续承重的前脚，前脚滑动会减弱奖励。向后拖脚不能额外得分，后轮允许滚动。 |

仿真和想象使用相同的奖励函数。每条想象轨迹继承采样时刻之前至多 14 步的真实位移，随后用 WM 预测的位移逐步更新。每个环境单独清空回合历史。策略启动后，仅仿真采样在动作裁剪前叠加标准差 0.05、相邻步相关系数 0.85 的高斯噪声。噪声跨采样批次连续，跨回合重采样。位移窗口、探索噪声和几何安全目标均不进入部署策略。

## 约束外张和漏踩

启动脚本使用 `gait_reward_version=4`、`wheel_wm_version=1`。按策略更新计数，第 1 至 1000 轮用较轻的辅助惩罚，之后在下表各节点之间线性插值。第 5000 轮起维持全额。实采和想象使用同一轮的权重，换布局不重置。

| 更新轮次 | 步宽及相位 | 落点跟踪 | 接近玩具 | 轮端专项 |
| --- | ---: | ---: | ---: | ---: |
| 1 至 1000 | 20% | 10% | 20% | 20% |
| 3000 | 60% | 60% | 70% | 70% |
| 5000 起 | 100% | 100% | 100% | 100% |

依次检查 `gait_cost_scale`、`target_window_scale`、`approach_cost_scale` 和 `wheel_cost_scale`。实测碰撞事件的扣分另按训练时间调整，超限判定始终使用原阈值。

在机身的水平航向坐标系内，每个控制步都根据正运动学计算四脚位置。前宽和后宽分别取同一时刻左脚与右脚的横向坐标差，前后跨度取两前足与两后轮的平均纵向坐标差。不能用不同时间的两个落点来确定后宽。

| 步态 | 前宽 | 后宽 | 前后跨度 | 前宽、后宽、跨度的权重 |
| --- | --- | --- | --- | --- |
| 对角小跑 | 33.23 ± 3 cm | 26.84 ± 3 cm | 36 ± 6 cm | 0.375、0.375、0.25 |

这些区间是成对几何量的免罚范围。单脚横向偏差另留 3.5 cm，纵向在步态行程两端各留 4 cm。超出后先按二次函数扣分，超出 2 cm 后转为线性。避障需要横移时仍可选择所有合法、可达的候选，越接近自然腿宽的候选越有利。后轮继续允许滚动。

- `spread_cost` 同时约束三项间距和单脚位置，避免一侧收拢、另一侧过度外伸。
- `phase_cost` 同时惩罚四脚平均接触误差和最差一脚的误差。支撑期脚悬空还会产生高度梯度。小跑按对角相位计算。
- `landing_cost` 在预定落地前后各 80 ms 内按三角窗跟踪锁定的安全目标。即使该脚未承重也能纠偏，超过约 12.5 cm 后仍有位置梯度。无有效目标时跳过这一脚。摆动中段可以跨过玩具。
- `approach_cost` 对每条腿分别计算足端和小腿的三维扫掠间隙，包含后轮轮缘和轮毂。全额时每条腿在间隙 20 mm 处扣 0.20 分。保留真实碰撞计次和力惩罚。

## 精准落地

FPM 接管后，每只脚在预测位置周围查询 9×9 个高程点。间距 2.5 cm，视野 20×20 cm。Actor 输入 388 维，含 56 维本体与指令、324 维高程和 8 维预测落点。训练与评估都用策略自己产生动作。训练没有 Teacher 动作 MSE。

- 几何安全目标用于奖励、Critic 和落地诊断。按前足圆盘、后轮矩形和 2 mm 余量筛选，并检查 IK 可达性。目标偏移不进入 Actor，无合法目标也不会切换到步态或 IK 控制器。
- 抬脚高度和轨迹由策略学习。摆动净空和小腿、机身擦碰由三维检测和物理接触项处理。
- 落地奖励中，前脚按 22 mm 半径、每个后轮按沿航向的五个点近似。末端间隙软目标为 12 mm。轮廓重叠惩罚按接触量的正增量加当前承重的 10% 加权。未承重时不扣轮廓重叠分。想象中使用 WM 接触概率。脚掌中心合法但边缘重叠时不发正落足奖励。另约束落点误差、前脚滑动和落地竖直速度，保留后轮滚动。
- 训练时查看 `field_precise_1cm_rate`、`field_landing_overlap_rate`、`field_toy_rate` 和 `stance_slip_mps`。对应评估汇总的三个比例为 `precision_1cm_rate`、`landing_overlap_rate`、`field_toy_rate`，分别表示安全且误差不超过 1 cm、落地轮廓重叠、落地控制步该足实测碰玩具的比例。分母都是玩具区实际落地足次。

## 启动

`tools/contact_course.sh` 默认使用 [`deploy` 随机域](DEPLOY_DR.md) 和 `fan` 航点。可单独设置 `DR_PROFILE=off` 或 `WAYPOINT_MODE=straight` 做对照。迁移初始化时须匹配存档的随机域。直接调用 Python 训练入口时，传入 `--dr-profile deploy --waypoint-mode fan`，并设置 `IMAGINATION_MICROBATCH=512`，即可复现脚本的随机域、航点与分组设置。每次仍采样 2048 条想象轨迹。

先按 [安装说明](START_HERE.md) 准备环境和本地资产。请在独立目录使用新版本，保留原实验的代码、输出和权重。确认 GPU 和训练预算后手动启动。以下示例以 24 小时为上限，默认 512 个环境、40 步真实采样。BPTT 固定展开 32 步，WM 监督窗口最多 8 步，想象轨迹每批 2048 条。遇坏触地事件时截断回传。策略启动后的仿真采样在归一化动作上加入标准差 0.05 的探索噪声，再按限位裁剪。Actor 学习率在剩余预算的前 55%内为 `3e-5`，随后为 `1e-5`。

### 准备独立工作树

在已有 `.venv` 和 `assets/t1.xml` 的 Toy 仓库根目录执行一次，目标目录应当尚未创建。新工作树共用已有依赖和本地模型，训练产物分开存放。

```bash
(
  set -eu
  ROOT=$(pwd -P)
  test -x "$ROOT/.venv/bin/python"
  test -s "$ROOT/assets/t1.xml"
  work="../toy-trot-wheel-wm-continue"
  git fetch origin experiment/tgi-no-teacher-risk
  git worktree add --detach "$work" FETCH_HEAD
  ln -s "$ROOT/.venv" "$work/.venv"
  ln -s "$ROOT/assets/t1.xml" "$work/assets/t1.xml"
) && cd ../toy-trot-wheel-wm-continue
```

确认首条 `metrics.jsonl` 的 `gait` 为 `trot`、`action_contract` 为 `direct_joint_v1`、`continue_on_contact` 为 `true`。日志里的 `trot-clearance` 是奖励配置名。每次启动都创建独立的 `runs/direct-trot-wheel-*` 目录。

### 单独启动或恢复小跑

在小跑工作树根目录执行以下两条命令之一。第一条从头训练，第二条用本分支兼容的 388 维小跑权重初始化。

```bash
bash tools/contact_course.sh 86400
bash tools/contact_course.sh 86400 /path/to/direct-trot-strict/latest.pt
```

启动脚本接受 1 到 86400 的整数秒数，可以用 `NUM_ENVS=64` 或 `DEVICE=cuda:1` 覆盖默认设置。每次都会创建新输出目录。首次编译和最后一次完整更新会占用额外时间。建议先在较少的环境中验证显存。

脚本默认每组 512 条，显存紧张时可用 `IMAGINATION_MICROBATCH=256 bash tools/contact_course.sh 64800`。每次先抽取全部 2048 个起点，再分组展开完整 32 步，按组大小加权累积梯度，最后统一裁剪并更新 Actor 一次。每条轨迹的时长、采样数和更新次数保持不变。查看日志中的 `imagination_batch` 和 `imagination_microbatch` 确认设置。

脚本的第二个参数对应 `--init-from`，用于迁移同一步态、步频、占空比、速度、抬脚高度、阻尼与 DR 配置的 388 维 `trot`、`direct_joint_v1` 权重。迁移会重建 Critic 和优化器，课程从 16 个玩具、第 1 轮开始，`init_iteration` 显示原轮次。

- 旧版无教师小跑权重没有轮端 WM 版本号，仅加载 Actor 和 FPM，重新训练 WM。`init_wm_transferred=false`。
- 兼容的 `wheel_wm_version=1` 权重额外加载 1024 宽 WM，`init_wm_transferred=true`。
- 其他显式 WM 版本、含 IK 的策略和其他步态均不支持迁移。

同版继续课程断点可按下面的方式恢复，保留原预算、布局进度、晋级记录和已完成回合的汇总。重建仿真环境时，未结束的回合不计入统计。示例适用于脚本启动的 86400 秒实验。

```bash
IMAGINATION_MICROBATCH=512 .venv/bin/python -m tools.strict_timed --device cuda:0 --num-envs 512 --rollout 40 \
  --continue-on-contact --reward-profile trot-clearance --dr-profile deploy --waypoint-mode fan --limit-n 0.5 \
  --budget 86400 --seconds 86400 --resume /path/to/contact-run/latest.pt \
  --out "runs/contact-resume-$(date +%Y%m%d-%H%M%S)"
```

## 如何升降级

**策略训练前 1000 轮允许晋级，暂缓降级**。正常换布局，已结算的窗口不积累降级次数。第 1001 轮起，按结算轮次恢复下述降级规则。`block_demote_guard` 显示保护是否生效。`block_demotion_reason` 记录完整窗口的信号，`low_goal` 表示低到达率，`high_impact` 表示高碰撞。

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

连续两个布局到达率都低于 25% 时降一级。在 16 件阶段，如果连续三个布局都满足到达率 ≥ 65%、轻碰达标率 < 10%、平均碰撞次数 > 4、平均峰值 > 210 N，则先退回 8 件练习。只满足其中一部分条件不会触发这条回退规则。其余情况保持密度并换种子。

`block_gate_result` 显示当前最先未通过的条件，`pass` 表示当前指标达标。等 `block_decision` 从 `collect` 变为 `hold`、`promote` 或 `demote` 再判断该布局的实际结果。查看 `block_next_toys`、`block_streak` 和 `block_impact_streak` 可核对下一档和连续计数。

需要单独比较课程时，运行 `CONTACT_COURSE=classic bash tools/contact_course.sh 86400` 或显式传入 `--contact-course classic`。这会保留新步态奖励，恢复 16 → 32 → 64 → 96 → 112 和每档 50% 的旧门槛。同版 `--resume` 自动恢复原课程模式。

## 如何计次和扣分

同一个玩具同时碰到多个部位或接触点，只记一次。连续 5 个物理子步（20 ms）都未超限后再次接触才记下一次。两个玩具同时碰到则各计一次。回合内的累计碰撞扣分如下，按每步新增量扣除。

```text
w × [2.5 × 碰撞次数 + 1.5 × Σ log(1 + 每次峰值力 / 20 N)
     + 20 × 接触秒数 + 0.1 × 冲量估计值(N·s)]
```

只在事件峰值升高时补扣增量。实际超限时长按所有玩具的时间并集计算。冲量估计值按每件玩具在每个子步的最大超限单点力模长积分后相加。20 ms 去抖等待不计入接触时间或冲量。计时课程在前 20% 预算里把 w 从 0.35 线性提高到 1，随后维持全额。固定场景的 `tools.strict train --start-line-only --continue-on-contact` 直接使用全额。

轮端专项每个控制步按轮计算。轮顶、轮前或轮后任意一处碰玩具超限，则该轮追加 `0.40 × wheel_cost_scale`，同一轮同一步多处命中只扣一次。地面支撑不触发碰撞扣分。想象中用三个方向的预测概率计算至少一处命中的近似概率。训练日志的 `wheel_stumble_cost` 含顶撞，`wheel_stumble_rate` 只统计前后侧撞。

真实接触代价进入 Critic 的真实回报。Actor 在想象轨迹中用各部位扫过的玩具间隙和 WM 预测的对应部位平均力计算可微近似。想象代价不等于求解器测得的峰值力，也不会写入真实碰撞统计。

## 查看结果

策略启动后查看 `wm_grad` 和 `policy_grad` 是否有限，再观察 `wheel_speed_mae_rad_s`、`wheel_torque_mae_nm`、`wheel_force_error_n` 和 `wheel_hit_brier`。这些是采样训练窗口内的误差。空闲分区也参与平均，需配合[轮端短测](README.md#轮端动力学与验证)查看实际发生侧撞时的误差。`imagined_wheel_cut_share` 记录预测到新轮端碰撞分区的步数占比。

先对照相同布局、起始相位和无探索噪声的评估。检查 `front_width_cm`、`rear_width_cm`、`fore_hind_span_cm` 及对应的 `*_p95_cm`。训练按采样批次、评估 JSONL 按单回合统计。评估汇总中的平均宽度和跨度按回合等权，`gentle_goal_rate` 与训练使用同一轻碰定义。

`stance_loaded_per_foot`、`swing_unloaded_per_foot`、`field_target_error_cm_per_foot` 按左前、右前、左后、右后排列，缺少对应样本时显示 null。若某脚触地次数少，先查支撑期是否悬空、摆动期是否拖地。训练的 `completed_steps_per_foot` 只统计本批次内完整离地、抬高至少 1 cm 再触地的步数。跨批次的动作不计入，多批次一起看更可靠。

每次更新写入 `metrics.jsonl`。正式课程每个完成的回合在 `episodes.jsonl` 占一行，跨 40 步采样窗口累计。尚未完成回合时，回合均值为 null。计时训练的每个 `part-*.zip` 只含上次打包后新增的日志行。

| 关注的问题 | 指标 |
| --- | --- |
| 能否走完，是否无碰撞走完 | `block_goal_rate`、`block_clean_goal_rate` |
| 满足次数和力限制并到达的比例 | `block_gentle_goal_rate` |
| 当前布局平均每回合碰几次，每米净前进碰几次 | `block_mean_toy_events`、`block_events_per_net_m` |
| 当前布局各回合峰值力的均值，含零接触回合 | `block_mean_peak_force_n` |
| 本轮结束的回合中，按事件平均的峰值力 | `episode_mean_event_peak_n` |
| 单回合碰了谁，碰了几次 | `toy_ids`、`unique_toys`、`toy_events` |
| 单回合接触强度 | `peak_toy_force_n`、`mean_event_peak_n`、`toy_contact_s`、`toy_impulse_ns` |
| 单回合结果 | `dx_m`、`steps`、`reason`、`clean_goal`、`contact_goal` |

`toy_terminations` 在继续模式下恒为 0。`toy_contact_steps` 统计发生接触的控制步数。判断改进需同时看完成率、每米碰撞次数、事件峰值力和接触时长，避免把少走、慢走或一次长时间拖碰误判为改进。

## 单个策略的评估与导出

将 `RUN` 换成启动脚本打印的实际目录。只传 `--checkpoint` 时，评估只执行该策略。部署接口见[导出策略](README.md#导出策略)。

```bash
RUN=/path/to/direct-trot-wheel-run
.venv/bin/python -m tools.strict eval --device cpu --checkpoint "$RUN/latest.pt" \
  --continue-on-contact --waypoint-mode fan --dr-profile deploy --toys 16 --limit-n 0.5 --seeds 101 102 103 --steps 900 \
  --no-trace --output "$RUN/eval-full.jsonl"
.venv/bin/python -m tools.export_policy --checkpoint "$RUN/latest.pt" --output "$RUN/policy.ts"
```

## 同条件配对评估

跨步态比较时，在各自工作树中按上一节分别评估，保持密度、种子、起始相位、步数和碰撞阈值一致，再比较两份汇总。不要把不同步态的存档一起传给 `--checkpoint`。

同版本、同一步态的两组权重用同一批未参与训练的种子、相位、步数和力阈值。先测 16 件玩具，再逐级增加。下面两次评估分别统计整程碰撞和原来的首碰终止。比较碰撞次数与力时，在同一个继续模式下比较两个权重。旧 WM 与新 WM 对比时，在各自分支分别评估并对照汇总结果。

```bash
OLD=/path/to/wheel-wm-baseline/latest.pt
NEW=/path/to/contact-run/latest.pt
PAIR="runs/contact-eval-$(date +%Y%m%d-%H%M%S)"
COMMON=(--device cpu --toys 16 --limit-n 0.5 --dr-profile deploy --waypoint-mode fan --seeds 101 102 103 \
        --steps 900 --checkpoint "$OLD" "$NEW" --no-trace)
.venv/bin/python -m tools.strict eval "${COMMON[@]}" --continue-on-contact --output "$PAIR-full.jsonl"
.venv/bin/python -m tools.strict eval "${COMMON[@]}" --output "$PAIR-strict.jsonl"
```

查看各自的 `*-summary.json`，按 `controller_index` 区分同名权重。继续模式的带碰撞到达单独列为 `contact_goal`，不会计入无碰撞到达。

## 检查起步和梯度

先在 `metrics.jsonl` 查看下列指标。训练采样含噪声，判断是否学会行走需另看无噪声策略在相同起点和种子上的净位移、跌倒、碰撞和到达率。

| 指标 | 含义 |
| --- | --- |
| `net_forward_mps`、`stall_rate`、`reverse_rate` | 15 步窗口速度均值、低于 0.02 m/s 的比例（含后退）、低于 −0.02 m/s 的比例 |
| `swing_unloaded_rate`、`stance_loaded_rate` | 按下一时刻步态相位划分的真实卸载率和支撑率，单独看 `gait_agreement` 容易高估站立时的表现 |
| `completed_step_count`、`step_length_cm` | 批内完整离地再着地、期间足底世界高度至少 1 cm 的足次和平均有符号 X 位移，无有效足次时步长为 null。跨批次、跨回合不拼接，玩具区高度以地板为基准。 |
| `stall_reward`、`swing_forward_reward`、`push_reward` | 分别为停滞、前摆、支撑推进的每步平均分 |

轮端统计来自真实仿真的接触求解器，按左后轮、右后轮分别记录。每个 4 ms 子步按指向轮子的接触法向量分区，再汇总各区的力。每个 20 ms 控制步内，底部支撑和前向撞击可以同时出现。同一步内任一子步、单点对玩具的力超过 0.5 N 就记录相应分区命中。以下各率的分母均为批内全部环境控制步数，平均力包含没有接触的步。

| 轮端指标 | 含义 |
| --- | --- |
| `wheel_toy_hit_rate_by_sector` | 两轮各四项，依次是底、顶、前、后分区的玩具命中率 |
| `wheel_stumble_rate` | 前或后分区撞上玩具的步数占比 |
| `wheel_supported_stumble_rate` | 发生上述撞击，且该轮同期底部平均竖直力超过 2 N 的步数占比 |
| `wheel_sustained_stumble_rate` | 在上一行条件下，再要求该轮前一步也有底部支撑 |
| `wheel_ground_bottom_fz_n`、`wheel_toy_bottom_fz_n`、`wheel_toy_top_fz_n` | 地面对底部、玩具对底部和玩具对顶部的有符号平均竖直力，单位 N |
| `wheel_toy_side_fxy_n` | 前后分区各自对玩具的水平接触力取模后相加，再取均值，单位 N |

诊断关闭域随机化的继续行走权重时，用同一分支和同一份本地模型。下面的 CPU 命令读取权重并生成新报告，不会修改训练状态。

```bash
RUN=/path/to/contact-run
.venv/bin/python -m tools.gait_bptt "$RUN/latest.pt" --output "$RUN/gait-$(date +%Y%m%d-%H%M%S).json"
```

报告中 `simulation.policy` 是无噪声策略，`bptt.mean_reward_steps` 是实际参与反传的平均奖励步数。各项 Actor 梯度范数相对总梯度的比值不能相加。用 `home_impulse.horizons` 对照 WM 和仿真在固定站姿下的响应，单个姿态的方向一致性不代表完整步行能力。

## 验证 32 步梯度

第一条测试把坏落地设在第 32 步，通过中心差分检查第 1 步动作的导数，另在第 16 步注入事件或终止以验证截断。后两条命令用本分支的 388 维权重做灵敏度测试，保留 WM 接触预测和事件门控。探针只用 32 个初始姿态，正式训练的想象批量为 2048。`--reference` 单独采集平地对照姿态。策略通关率须另行评估。

```bash
.venv/bin/python -m pytest -q tests/test_landing_bptt.py tests/test_precise_gait.py
read -r -p '新版训练目录 ' OUT
PROBE=$(mktemp -d "$OUT/probe-XXXXXXXX")
.venv/bin/python -m tools.strict eval --reference --device cpu --toys 0 --steps 160 --seeds 101 \
  --continue-on-contact --output "$PROBE/flat.jsonl"
.venv/bin/python -m tools.check_landing_bptt "$OUT/latest.pt" \
  --trace "$PROBE/flat-traces/toy-000-000-seed-101-lane-000.npz"
```
