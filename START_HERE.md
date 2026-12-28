# QYRO T1 精准落足实验交接

## V2 从零直训与多卡入口

[步态退火、网络、梯度与多卡测量](docs/T1_V2_RL_Gait.html)。分支 `experiment/toy-k-v2-rl-gait`，使用原有 Isaac Lab 3.1 环境和本地 `assets/t1.xml`。激活环境后设 `export PY="$(command -v python)"`。GPU 编号是示例，替换为分配的空闲卡。下列各训练命令独立选择，`--plan` 仅做 CPU 预检。

```bash
bash distill.sh rl-gait --gpus 1 --plan
bash distill.sh rl-gait --gpus 1 --num-envs 1024 --iters 50000 --out runs/v2-gait

# 同一个模型，单机双卡，每卡 512 个环境
bash distill.sh rl-gait --gpus 1,3 --num-envs 512 --iters 50000 --out runs/v2-gait-2
# 断点恢复时保留卡数。恢复课程和优化器，重新创建仿真与观测历史
bash distill.sh rl-gait --gpus 1,3 --resume --out runs/v2-gait-2 --iters 50000

# 已蒸馏的学生做独立 RL 微调，保留其架构和微调奖励
bash distill.sh rl-finetune "$SRC" --gpus 4,6 --num-envs 512 --iters 5000 --out runs/rl-ft-2

# 多个独立实验。把示例中的源文件换成实际蒸馏存档，检查后加 --run 执行
python -m tools.toy_gpu_queue --gpus 1,3 --jobs docs/toy_jobs.example.json --out runs/toy-queue
# 同轮次、同全局批量的对照。条件不匹配时只报告实测速度
python -m tools.toy_efficiency runs/v2-gait-2 --baseline runs/v2-gait --last 100
```

`rl-gait` 拒绝教师与旧学生权重。前向采用完整 V2，动作直接来自学生。每 25 轮换图并保存，不插入评估。每 100 轮用确定性回合决定是否放松 Trot 约束，保留全强度物理和强视觉随机化。单模型同步仅对直训及独立 RL 微调开放。原教师、蒸馏和微调可用独立多卡队列，每个新任务提供一个独立的 `--out`，队列内部不再传 `--gpus`。多卡仅主进程写权重和 `metrics.jsonl`。子进程保留 `rank-01/worker.jsonl` 等诊断记录。

## 蒸馏学生的独立 PPO 微调

[逐实验网络、梯度和训练手册](docs/Student_RL_Finetune.html) 覆盖 K、K-Motion、Action-Risk、并行落足、Single-Lock、Memory-M 和 Mix 学生。沿用原始机器人资产，优先使用完整蒸馏存档。先只读核对网络和权重，再按分配的 GPU 选择一组启动。

```bash
SRC=/path/to/distilled/latest.pt
OUT="runs/rl-$(date +%Y%m%d-%H%M%S)"
bash distill.sh rl-finetune "$SRC" --plan
CUDA_VISIBLE_DEVICES=1 bash distill.sh rl-finetune "$SRC" --out "$OUT" --iters 5000
# 仅恢复同一微调任务，轮次为微调累计目标
CUDA_VISIBLE_DEVICES=1 bash distill.sh rl-finetune "$OUT/latest.pt" --resume --out "$OUT" --iters 10000
```

仅用学生控制，全强物理与强 V25 视觉随机域。原版 `finetune` 保留其蒸馏课程约束。新入口从零计微调轮次，首次迁移重建优化器，保留原始蒸馏目录。输出 `student.pt` 供学生回放和评估，`latest.pt` 用于恢复。每次启动首轮和每 100 轮记录各模块的实际参数改变量，效果须用相同布局和密度的确定性评估确认。

## 原有实验入口

[猫步碰撞后继续行走课程](CONTACT_COURSE.md) 由 `bash tools/contact_course.sh 预算秒数` 启动。脚本默认选择 [cat-smooth 精准落地猫步](CAT_GAIT.md)，允许摆腿越过玩具，在落地和承重时检查足底轮廓，按整回合的到达率、碰撞次数和峰值力升降难度。下文的原有 strict 命令仍会在首次超限接触时结束回合。

在 Linux x86_64 上进入此仓库。先按[资产说明](assets/README.md)安装本地仿真资产。使用 Bash、Git、uv 和可联网的 Python 安装环境。无需相邻的 mjlab 工程、Isaac Lab 或原作者账号。大体积第三方依赖由锁定清单安装。回放使用 CPU，窗口需要本地图形桌面。

## TGI 32 步训练

新策略请用新目录从头训练。续训或迁移初始化要求匹配的 `learner.action_contract = world_ik_v1` 和 56 维本体与指令。旧 54 维版本只用于回放与评估。每轮日志核对 `bptt_steps=32`、`wm_window=8`、`imagination_batch=4096（CUDA 计时训练）`。真实 rollout 默认 40 步，BPTT 固定 32 步（640 ms）。终止和坏触地仍按事件截断。世界模型用最多 8 步连续真实样本监督，遇到重置或采样边界就截断。真实起点不足指定批量时有放回抽样。

世界模型默认 1024×3，Actor 512/256/128，Critic 512/256，FPM 128/128。折扣 0.99，λ 为 0.95。所有新训练步态的 Actor 输入共 396 维，依次为含指令的本体观测 56、相对高度 324、预测落足 XY 8、安全点减预测点 8。Critic 为 453 维。旧 5×5 存档使用 100 个相对高度，配合五维指令时 Actor 为 172 维，Critic 为 229 维。此类存档仅用于回放和评估。坐标按机身航向排列，单位米，无候选时该腿偏移归零。显式 Guidance 仍沿用无解保护。更大的网络和展开长度会增加显存用量，先用 16 件玩具做一次更新。

新策略和 FPM 使用[五维终点指令](README.md#世界坐标落足与五维终点指令)，包括航向系相对 XY、偏航误差的正弦和余弦、当前回合剩余秒数。改变评估步数也会改变倒计时，配对比较时保持 `--steps` 一致。

## 1　安装与检查

```bash
bash install.sh cpu
.venv/bin/list-envs | grep QYRO
bash tools/local.sh test
```

本机使用 NVIDIA GPU 训练时，将安装命令换为 `bash install.sh cu128`。脚本通过 uv 创建 Python 3.12 环境并可编辑安装项目。CPU 模式仅替换 Torch 和 torchvision 的构建，移除 GPU 专用依赖。首次编译 Warp 内核需要时间。

| mjlab 任务 ID | 用途 |
| --- | --- |
| `Mjlab-QYRO-T1-Foothold-TGI-Strict` | 推荐实验。任一机器人部位与玩具在单个接触点的三维合力模长严格大于 0.5 N 即判失败 |
| `Mjlab-QYRO-T1-Foothold-TGI` | 复现早期目标，记录碰玩具但不因此终止 |

注册来自 `pyproject.toml` 的 `mjlab.tasks` 入口及 `qyro_t1/registry.py`。两者均使用自定义 TGI 训练器，训练默认 64 个并行环境，回放 1 个。每个控制周期检查 5 个 4 ms 子步。任一子步超限就记录首个部位、力值和子步，控制周期末以真正的终止信号结束该环境，清除同周期成功奖励并阻断价值回传。其他环境继续。地面支撑、自碰撞及恰好 0.5 N 均不会触发此项。世界模型使用的力标签仍是 5 子步均值。预测轨迹使用地形风险和事件截断，真实超限来自求解器。

## 2　选择权重及回放

如有单独提供的 strict 基线，可用 `./play.sh --checkpoint runs/strict-current/latest.pt --training-scene --once`。在原命令后加 `--dr-profile dynamics` 即可用动力学扰动测试旧策略。

```bash
./play.sh --checkpoint runs/current/latest.pt --limit-n 0.5 --seed 101 --paused --body FL-shank
./play.sh --checkpoint runs/latest.pt --limit-n 0.5 --seed 101 --once
./play.sh --reference --limit-n 0.5 --seed 101 --once
./play.sh --headless --steps 100 --commands 5 --diagnostics 5
```

`runs/latest.pt` 是原第 40 轮，`runs/current/latest.pt` 是原第 1168 轮。较新的训练属于另一个实验，本源码仓库不包括任何历史存档。迭代号仅在同一实验内可比。默认回放使用 112 个玩具，`--training-scene` 按存档的地形回放。空格暂停，右箭头单步，1 和 2 开关 FPM 点和四足扫描（所有新训练的步态均为 9×9，旧存档可回放 5×5），3 和 4 开关接触几何和力对照，方括号切换部位，O 显示本体和指令观测。完整键位见 [README](README.md)。

## 3　从头训练与评测

[逐回合动力学随机化](DOMAIN_RANDOMIZATION.md)在 strict 训练、评估和回放时都使用 `--dr-profile dynamics`。省略则保持名义物理参数。先用下面命令在 CPU 上检查流程。每次使用新的输出目录，避免覆盖存档。没有传入 `--resume` 就从随机初始化开始。

```bash
.venv/bin/python -m tools.strict train --device cpu --toys 16 --num-envs 4 --rollout 8 --iters 1 --out runs/check-cpu
.venv/bin/python -m tools.strict eval --checkpoint runs/latest.pt runs/current/latest.pt --toys 112 --seeds 101 102 103 --output runs/strict-eval.jsonl
.venv/bin/python -m tools.strict eval --guidance --toys 112 --seeds 101 102 103
```

mjlab 自带命令行也能直接训练。该入口固定使用 112 个玩具。下例只验证一个 CPU 更新。

```bash
.venv/bin/train Mjlab-QYRO-T1-Foothold-TGI-Strict --env.scene.num-envs 2 --agent.num-steps-per-env 5 --agent.max-iterations 1 --gpu-ids None
```

以下两种 GPU 训练可独立运行。第一条固定密度。第二条按起跑线回合的无碰撞到达率调整玩具数量。两种训练和策略评估都用仿真地形选点，按实时姿态求解 IK 参考，再叠加策略补偿。训练不采集 Teacher 动作标签。加 `--guidance` 可单独评估不含网络补偿的引导器。

```bash
.venv/bin/python -m tools.strict train --device cuda:0 --toys 32 --iters 200 --out runs/fixed32
.venv/bin/python -m tools.strict_timed --device cuda:0 --gait cat-smooth --seconds 86400 --budget 86400 --out runs/curriculum24
```

固定场地训练可加 `--resume <权重路径>`，场地由本次命令指定。首碰终止课程只接受同一版本、相同阈值和总预算的课程存档，接续时设置原 `--budget`、剩余 `--seconds` 和新目录。恢复网络与优化器，重新创建并行仿真。历史 `python -m t1.train` 和 `tools.timed_train` 保留早期奖励和终止规则。

### 首碰终止课程如何升降级

前 1000 轮结算的窗口可以晋级，低分不会累计或降级。第 1001 轮起恢复下述降级规则。查看 `strict_demote_guard` 和 `strict_demotion_reason`。

`tools.strict_timed` 默认从 16 个玩具开始，保留混合起点和首次超限接触终止。仅统计从起跑线出发的回合。成功指在回合结束时到达终点且未发生超限碰撞。同一步过线和碰撞记失败。摔倒、出界、显式引导无解、未过线超时都计入分母。

- 每个布局按出发顺序选取 `max(128, 2 × 并行环境数)` 个起跑线回合，2048 环境默认 4096 个。可用 `--success-episodes` 指定数量。等所有选中回合结束再换布局，避免优先统计早撞停的回合。中段起步的样本继续用于学习。
- 连续两个不同布局无碰撞到达率均 ≥ 65% 升一级，连续两个均 < 25% 降一级。中间区间清空连续次数。每次结算都更换布局，训练种子从 2000 递增。
- 从易到难依次为 4、8、16、32、64、96、112 和混合密度。混合档按布局循环使用 96、112、128、112 个玩具。112 档起 Actor 学习率从 `3e-5` 降到 `1e-5`。降档时相应恢复。
- `--seconds` 和 `--budget` 只限定运行时长，`--block-seconds` 不影响首碰终止课程。查看 `metrics.jsonl` 的 `strict_episodes`、`strict_pending`、`strict_window` 和 `strict_success_rate`。未完成回合时成功率为 `null`。以 `strict_decision` 的 `hold`、`promote`、`demote` 行读取本布局最终结果和 `strict_next_toys`，`collect` 表示仍在采样。
- 原按时间升级的 strict 存档请在原版本续训。切换成功率课程时使用新目录从头训练。同版续训保留档位、布局、连续次数和已完成回合的统计，未结束的回合在新仿真中补采。省略 `--success-episodes` 会沿用存档值。

以上规则仅用于默认的首碰终止课程。使用 `tools/contact_course.sh` 时仍按原有的[碰撞后继续行走课程](CONTACT_COURSE.md)训练。

### 起步、步态和密集场

`tools.strict train` 和 `tools.strict_timed` 新实验默认用 `stable-progress`。使用新目录从头训练，旧权重可以直接做评估。旧权重沿用原指令维度和输出形式，比较时请记录评估源码版本。训练日志和存档的 `record.reward_profile` 记录训练目标，固定场地续训要求奖励版本相同。首碰终止课程还检查源码、runner、随机化版本、阈值和原预算。

| 训练参数 | 用途 |
| --- | --- |
| `--reward-profile legacy` | 原始目标，前进项为每步世界系 x 位移乘 2 |
| `--reward-profile launch-stability --start-line-only` | 固定起点消融。只在原奖励上增加起步倾斜、掉高和翻转速度惩罚，从 x 为 0.35 m 到 0.55 m 逐渐退出 |
| `--reward-profile stable-progress` | 保留起步约束，同时奖励稳定前进、按相位接触和安全摆腿。可用混合起点和首碰终止课程 |

默认目标速度 0.20 m/s，每个控制步 20 ms。机身直立、高 0.38 m 且横滚俯仰角速为零时，每步存活最多加 0.5 分，前进 4 mm 最多再加 1.5 分。超速不多得分，后退按位移扣分。偏离稳定姿态会衰减两项正奖励。跌倒、出界、严格模式超限碰撞或显式引导无解的失败步，两项都为零。世界模型用同一可导目标，实际碰撞由仿真求解器判定。

默认精准猫步的频率为 0.86 Hz，支撑占比为 79.3%。另有 1.65 Hz、60% 支撑占比的对角小跑。接触奖励允许约 30 ms 的跟踪延迟，在支撑交接时平滑过渡，正落地奖励按落地时间窗衰减。持续不变的接触概率不会重复得分。玩具附近的摆腿目标在抬腿和下降时更高。用前足、前小腿、后轮下缘和后腿轮轴附近的采样球，在一步的中点与终点估计玩具间隙。该近似仅用于训练提示，落足目标按足底轮廓和 IK 可达性硬筛，碰撞仍逐个 4 ms 子步检查。

同协议小样本对照可在 CPU 上执行。三组都从相同起点、初始化和布局开始，每组 16 × 40 × 16 个控制步。正式训练按实际预算设置。先检查空场两相位，再看 16 个玩具和更密集场地。

```bash
set -e
OUT="runs/toy-ab-$(date +%Y%m%d-%H%M%S)"
for profile in legacy launch-stability stable-progress; do
  .venv/bin/python -m tools.strict train --device cpu --seed 7 --toys 16 \
    --dr-profile off --limit-n 0.5 --start-line-only --num-envs 16 --rollout 40 \
    --iters 16 --reward-profile "$profile" --out "$OUT/$profile"
done

weights=("$OUT/legacy/latest.pt" "$OUT/launch-stability/latest.pt" "$OUT/stable-progress/latest.pt")
.venv/bin/python -m tools.strict eval --device cpu --checkpoint "${weights[@]}" \
  --toys 0 --seeds 101 --limit-n 0.5 --steps 900 --output "$OUT/flat.jsonl"
.venv/bin/python -m tools.strict eval --device cpu --checkpoint "${weights[@]}" \
  --toys 16 32 64 96 112 --seeds 101 102 103 --limit-n 0.5 --steps 900 --output "$OUT/field.jsonl"
```

### 评估输出

只评一个权重时把 `--checkpoint` 后的列表换为该文件路径。每个密度、种子和控制器都跑 0 和 0.5 两个相位。不同密度用各自的布局。同一密度、种子内的控制器共享场景。默认不启用随机化。

- `field.jsonl` 每回合一行。碰撞时 `first_time_s` 和 `first_distance_m` 取首次超限的物理子步起点，`x_m` 取终止控制步末。开启轨迹时，`pre_event` 汇总首碰前的姿态、机高、横滚俯仰角速和关节跟踪 RMS。无碰撞时统计整个记录段。`first_tilt20_s` 仅用于定位首次倾角达到 20° 的时间，不参与终止。
- `field-summary.json` 的 `groups` 按密度、控制器和相位分组。`phase="all"` 合计两种相位。`checkpoint_index` 从 0 起按传入顺序编号，`training_reward_profile` 来自存档，缺失时为 null。评估的 `reward_profile` 统一用于重算奖励。看无碰撞到达率和终止原因，再看首碰距离和部位。首碰均值仅统计碰撞回合，精准率以场内落足总数为分母。没有对应样本时为 null。
- `field-traces/` 每回合一个压缩 NPZ，按 JSONL 的 `trace_file` 定位。用 `--trace-dir` 指定目录或 `--no-trace` 仅写两份汇总。仅打印到终端时，需显式传 `--trace-dir` 才记录轨迹。使用新输出名，避免覆盖旧数据。

| 时间轴 | 主要字段 |
| --- | --- |
| 4 ms，物理步起点 | `imu_t`、`rpy`、`gyro`、`accel`、`projected_gravity`、`q`、`qd`、`q_cmd`、`torque`、`wheel_q_rad`、`wheel_qd_rad_s`、`contact_force_world_n` |
| 20 ms，策略决策前 | `control_t`、`control_phase`、14 关节角和角速度、`action_previous`、`actor_proprio` (56，含 `actor_command` 5 维)、`actor_terrain` (324 或 100)、`actor_foothold_xy_m` (8)、`actor_safe_delta_m` (8)、`actor_input_normalized` (396 或 172)、`fpm_offset_local_m` |
| 同一控制步的指令与结果 | `command_phase`、`clock_stance`、`clock_soft_stance`、`clock_landing`、`action_requested`、`action_applied`、`contact_after`、`survival_reward`、`progress_reward`、`clock_reward`、`touchdown_reward`、`proximity_cost`、`reward` |

表中维度适用于新模型。`waypoint_command` 记录场地五维指令，`actor_command` 记录实际送入策略的指令。轨迹的 `actor_residual` 是策略补偿，`action_requested` 和 `action_applied` 是组合动作编码，`q_cmd` 是物理关节目标角。旧存档的 54 维观测沿用原三维指令。

IMU 为模拟机身原点真值。角速度为机身系 rad/s，加速度为去重力后的机身系 m/s²，关节角为 rad。参考控制器和引导器没有策略输入，读文件时检查 `policy_obs_present`。关节和接触组顺序见 NPZ 内的名称数组。记录截止在自动复位前。原始轨迹和模型保存在本地，勿提交到仓库。

## 4　可选的 Git 与 Colab 工作流

公司 GPU 使用 [AGENTS.md](AGENTS.md) 中的本地命令，不需要 Colab。若另外获批使用 Colab，仍不要提交 `runs/`、本地资产、授权文件或虚拟环境。

下列命令会分配计费 T4，需要 Linux 用户级 systemd。`--include-mjcf` 显式将训练必需的本地 `assets/t1.xml` 附加到临时 Colab 传输包。请先确认该模型可用于个人 Colab。只在确认资源预算后运行。首个终端运行训练和下载管理器，第二个终端在会话创建后挂载自己的 Drive。首次在发行包内启动前，如有随包的严格快照，请先按下方命令保留。

```bash
if [ -d runs/strict-current ] && [ ! -L runs/strict-current ]; then mv -n runs/strict-current runs/strict-snapshot; fi
python3 -m tools.long_job --strict --hours 24 --drive-backup --include-mjcf --dr-profile dynamics
```

```bash
colab --config "$(git rev-parse --absolute-git-dir)/colab/sessions.json" drivemount -s t1-foothold /content/drive
```

每次运行生成独立目录。运行中不要再次推送。检查 `git colab status`、`colab usage` 和云盘的 `QYRO_T1/<run-id>/progress.json`。本机离线时本地下载和续接暂停，远端仍受平台回收影响。需要提前停机时先确认本地或 Drive 的权重，再执行 `git colab stop`。管理器的小时数是含安装和收尾的资源上限，不能保证平台连续运行 24 小时。

训练依赖本地放置、未随仓库发布的 `assets/t1.xml`。ETH 模块的对应关系和许可见 [PROVENANCE](t1/eth/PROVENANCE.md) 与 [LICENSE](t1/eth/LICENSE)。原始机器人样机资料不随仓库发布。仿真研究权重未经真机验证。
