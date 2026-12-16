# T1 四足 PLANC + PPO

新分支 `experiment/planc-ppo` 从 `planc` 的 `30a4268c57f72d10326ebd174e66f4cf6fe5f728` 开发。五个 Isaac Lab ManagerBasedRLEnv 任务共用一个物理环境。速度指令控制直行，目标是落地避开玩具，也允许从上方跨过。仅用于仿真。旧版 `planc.sh`、mjlab、TGI 和旧权重继续留给原实验。

**当前结论**　CPU 已跑通从建模到五个任务各更新一次和配对评测的流程。一次更新的教师在 4 个玩具、布局 301 的两相位均后退出界。请先把空场走稳，再看首次落足。GPU 显存、吞吐、长训成功率和厘米级精度待测。

## 1 · 拉取和准备

Linux x86_64、Python 3.12。所有命令从项目根目录执行，下面的克隆步骤除外。在独立目录操作可以保留原工作树和虚拟环境。

```bash
git clone --single-branch --branch experiment/planc-ppo https://github.com/ChRis98Wang/toy.git toy-planc-ppo
cd toy-planc-ppo
git rev-parse HEAD
bash planc_ppo.sh list
```

已有 Isaac Lab 3.0 Newton 环境时直接激活。新环境可按下面的版本安装。CPU 实测用相应版本的 wheel 和 PyTorch 2.11.0+cpu，未在 CUDA 服务器上测试全新安装。请勿用根目录的旧 mjlab 锁文件安装这一组依赖。

```bash
python3.12 -m venv "$HOME/.venvs/t1-planc"
source "$HOME/.venvs/t1-planc/bin/activate"
python -m pip install --upgrade pip
python -m pip install 'isaaclab==3.0.0' 'rsl-rl-lib==5.5.1' pytest
python -c 'import torch, newton, isaaclab, rsl_rl; print(torch.__version__, torch.cuda.is_available())'
```

将自己的 `QYRO_T1_RoM.zip` 放在服务器用户主目录。以下操作已在 CPU 跑通。脚本校验原包 SHA-256、内部清单和 MJCF，直接由本地 URDF 构建无地面、无驱动器的碰撞 USD。无需 STL，未启用渲染。默认写至仓库外的 `~/.local/share/toy-planc-ppo`。已有解压目录时设置 `T1_ROM_DIR` 指向含 rom.py 的目录，并用不带 zip 参数的 prepare。已有 USD 会保留，切换版本请另设新的 `T1_ASSET` 路径。每次启动脚本都会采用同一组默认路径。

```bash
bash planc_ppo.sh prepare "$HOME/QYRO_T1_RoM.zip"
bash planc_ppo.sh test
bash planc_ppo.sh unique
OUT="runs/ppo-$(date +%Y%m%d-%H%M%S)"
bash planc_ppo.sh model --output "$OUT/model.json"
bash planc_ppo.sh validate_rom --sweep --output "$OUT/rom.json"
```

为单独复查原包，使用第二个 Python 3.12 环境。原包用 MuJoCo 4.1.0，Isaac Lab 的 Newton 1.6.1 / MJWarp 使用 MuJoCo 3.12 系列。原包的 run.py 会重建结果，下面只在副本上运行。复查原始包时实测 1,498 个名义窗口，240 ms 相位表均值 2.86 mm、P95 7.68 mm，真实载荷回放均值 0.081 mm。

```bash
KIT="${T1_ROM_DIR:-$HOME/.local/share/toy-planc-ppo/T1_RoM}"
TMP=$(mktemp -d)
cp -R "$KIT" "$TMP/T1_RoM"
python3.12 -m venv "$TMP/env"
"$TMP/env/bin/python" -m pip install -r "$TMP/T1_RoM/requirements.txt"
(cd "$TMP/T1_RoM" && sha256sum -c SHA256SUMS && "$TMP/env/bin/python" example.py && "$TMP/env/bin/python" run.py)
```

## 2 · 五个任务 ID

执行 `import planc_ppo.tasks` 会向 Gymnasium 注册这五项。可用 `python -m planc_ppo.tasks` 离线列出。在 Python 中可直接用 `gymnasium.make("planc_ppo.tasks:QYRO-T1-PLANC-Teacher-v0", asset=usd_path, device="cpu", num_envs=2)`，使用后调用 env.close()。外部 Isaac 的 parse_env_cfg 需要先设置 T1_ASSET。训练入口按 ID 选择观测和更新方法，评估从存档恢复相同 ID 并关闭观测及尺寸扰动。

| ID | Actor 输入 | 每环境步数 | 学习率 | 新训练的权重来源 |
|---|---:|---:|---:|---|
| `QYRO-T1-PLANC-Teacher-v0` | 187 | 24 | 0.001 | 随机初始化 |
| `QYRO-T1-PLANC-Distill-A-v0` | 131 | 120 | 0.0005 | 教师 latest.pt |
| `QYRO-T1-PLANC-Distill-B-v0` | 151 | 120 | 0.0005 | 同一教师 |
| `QYRO-T1-PLANC-Finetune-A-v0` | 131 | 24 | 0.0001 | 蒸馏 A |
| `QYRO-T1-PLANC-Finetune-B-v0` | 151 | 24 | 0.0001 | 蒸馏 B |

每个任务实际更新一次，自动传递权重。脚本不覆盖同名目录。这里及后文默认选一张可用 GPU，CPU 复测将 `--device cuda:0` 改为 `--device cpu`。CPU 版已跑 64 环境，GPU 版待测。

```bash
export CUDA_VISIBLE_DEVICES=0
bash planc_ppo.sh smoke --device cuda:0 --num-envs 64 --out "$OUT/smoke"
```

输出为 `smoke.jsonl` 和五个按 ID 命名的子目录。每个子目录含 experiment.json、metrics.jsonl、latest.pt 和仅使用对应 Actor 输入的 TorchScript policy.pt。训练、恢复、评估都读取 latest.pt。导出模型返回动作均值，执行前裁到 [−1,1]。存档按算法版本、资产哈希、任务阶段和输入类型校验，拒绝旧权重和 A/B 混用。

## 3 · 分阶段训练

以下轮数是起步预算。已验证每个阶段的 CPU 单次更新、跨阶段权重传递、同阶段恢复及模型导出。未运行下面的 GPU 长训。每条命令输出新目录，完整执行前先确认 GPU 余量。

```bash
T=QYRO-T1-PLANC-Teacher-v0
DEV=cuda:0
N=64
bash planc_ppo.sh train --task "$T" --device "$DEV" --num-envs "$N" --toys 0 \
  --start-stop --iters 500 --profile --out "$OUT/start"
bash planc_ppo.sh train --task "$T" --device "$DEV" --num-envs "$N" --toys 0 \
  --resume "$OUT/start/latest.pt" --iters 500 --out "$OUT/flat"
bash planc_ppo.sh evaluate --checkpoint "$OUT/flat/latest.pt" --device "$DEV" \
  --toys 0 --output "$OUT/flat-eval.jsonl"
```

`--start-stop` 用 0.4 秒加速，3.6 秒开始减速，在 4.0–4.5 秒保持零速度，然后再起步。常规模式全程指令 0.20 m/s。空场通过后可用左右开口分别训练和复核，交替时从上一块续训。以下给出一次左右交替示例。

```bash
TEACHER="$OUT/flat/latest.pt"
for SIDE in left right; do
  bash planc_ppo.sh train --task "$T" --device "$DEV" --num-envs "$N" --unique "$SIDE" \
    --resume "$TEACHER" --iters 100 --out "$OUT/opening-$SIDE"
  TEACHER="$OUT/opening-$SIDE/latest.pt"
  bash planc_ppo.sh evaluate --checkpoint "$TEACHER" --device "$DEV" --unique "$SIDE" \
    --output "$OUT/opening-$SIDE.jsonl"
done
```

固定开口仅验证起步左前脚。相位 0 在第一条动作前锁定，0.5 单报为外推。两种布局分别在 49 点中留下 1 个合法点。固定点 XY 为 (252.27, 216.15) 或 (252.27, 116.15) mm。命中要求首次有效触地、全足安全且中心距固定点不超过 12 mm。未触地算未命中。该诊断不能证明一般布局上的成功率。

可选自动课程按 0、4、8、16、32、64、96 件玩具推进。每个训练块使用一个新布局，所有并行环境复制该布局。每块结束后跑 20 个固定验证布局的两种起步相位。连续两次达标才升级，空场要求各相位无碰到达率至少 98%，其余级别要求总体至少 65%。这是课程门槛，正式空场验收另需各相位至少 100 回合。课程逻辑有单测，未跑完整训练。脚本通过独立进程重建场景，每次验证的 20 个布局会增加时间。训练块数和每块轮数都有限制。

```bash
bash planc_ppo.sh course --task "$T" --asset "${T1_ASSET:-$HOME/.local/share/toy-planc-ppo/T1.usda}" \
  --device "$DEV" --num-envs "$N" --resume "$TEACHER" --level 4 --blocks 20 --iters 250 --out "$OUT/course"
```

从 course.jsonl 中选择经过验证的 checkpoint 作为下文 TEACHER。每块可用 `--resume` 在新目录继续，续训会重置场景，新课程的连续通过计数重新开始。下面同时给出 A/B 两条链路，运行前确保教师有可模仿的行为。若只复测链路，可选用 smoke 中教师的 latest.pt。

```bash
for V in A B; do
  bash planc_ppo.sh train --task "QYRO-T1-PLANC-Distill-$V-v0" --teacher "$TEACHER" \
    --device "$DEV" --num-envs "$N" --toys 4 --seed 7 --layout-seed 2200 --iters 200 --out "$OUT/d$V"
  bash planc_ppo.sh train --task "QYRO-T1-PLANC-Finetune-$V-v0" --init-from "$OUT/d$V/latest.pt" \
    --device "$DEV" --num-envs "$N" --toys 4 --seed 7 --layout-seed 2300 --iters 500 --out "$OUT/f$V"
done
```

三个阶段的 MLP 隐层为 512、256、128。学生执行动作，冻结教师及归一化统计量在同一状态给出均值标签，使用 Huber 损失。微调仅用 PPO，加入玩具尺寸与观测扰动。A 读取指令、本体、上一步动作和 9×9 局部高程。B 增加每腿航向系目标三维、剩余时间、有效位，失效时整腿清零。教师与 Critic 还包含相位、接触和物理参考。**B 的外部目标和 A/B 的高程来自仿真真值**，尚未验证机载感知或实机部署。这里不使用 waypoint、ToF、世界模型、FPM 或 BPTT。

## 4 · 配对评估与性能

```bash
bash planc_ppo.sh evaluate --device "$DEV" --toys 4 --steps 900 --seeds 301 302 \
  --checkpoint "$TEACHER" "$OUT/dA/latest.pt" "$OUT/fA/latest.pt" "$OUT/dB/latest.pt" "$OUT/fB/latest.pt" \
  --output "$OUT/paired.jsonl"
bash planc_ppo.sh evaluate --device "$DEV" --toys 4 --steps 900 --seeds 301 302 \
  --checkpoint "$OUT/fB/latest.pt" --continue-on-contact --output "$OUT/continue.jsonl"
bash planc_ppo.sh evaluate --device "$DEV" --toys 16 --split test \
  --checkpoint "$OUT/fA/latest.pt" "$OUT/fB/latest.pt" --output "$OUT/holdout.jsonl"
bash planc_ppo.sh benchmark --device "$DEV" --toys 16 --warmup 2 --iters 5 \
  --sizes 512 1024 2048 4096 --out "$OUT/bench"
```

- 验证集 301–320，最终测试集 401–450。训练脚本禁止使用这些布局。每个布局同时跑 0 和 0.5，两条 lane 只记录首次终止前的轨迹。每条记录含足名、计划号、锁定位置、首次触地子步、实际圆柱中心和压力中心、时间误差、首碰和峰值。JSONL 同目录的 `*.summary.json` 按前后足及每条腿分别统计。缺失实测值为 null，未触地不会计成零误差。A 重点看 safe_per_attempt 和无碰到达率，B 另看 absolute_pressure_xy_m 与 missed_rate。
- 严格模式下每个 2 ms 子步任意部位与玩具接触超过 0.5 N 即失败。碰撞后继续独立记录，按玩具用 20 ms 无接触间隔分事件，统计接触时长并集与每米净前进碰撞数。地面首次触地需离地连续至少 20 ms 低于 1 N，随后第一次达到 1 N。计划漏步、摔倒、越界、无解和超时保留在失败统计。终点 x > 3.12 m。
- 压测先做 64 环境真实更新，再逐档启动独立进程。查看 bench/summary.json 和各规模的 process.log。CPU 已验证 64 和 8 环境两档以及失败退出，GPU 四档未测。physics_ms 包含每子步控制与物理推进。candidate_ms 和 force_ms 包含在 plan_ms 内。real_steps_per_s 的单位为每秒真实策略步。peak_cuda_mib 是 PyTorch 分配器峰值，未覆盖 Warp 原生显存。以相同无碰到达率比较时间时同时记录 chain_wall_s、验证耗时和启动至通过的实耗，不能只比较单轮速度。
- 固定 holdout 供最终盲测，目前未使用。长期验收还需验证空场两种起步、唯一合法区域命中率 ≥95%、B 前足绝对压力中心中位数 ≤10 mm、P95 ≤30 mm、漏步率 <2%，以及 16 个玩具连续两次无碰到达率 ≥65%。

## 5 · 实测边界

### 模型与规划

- M0 的 asset.py、model.py 核对 17 个惯性体、20 个碰撞体、16.190977 kg 和 14 个关节。前足半径 22 mm，后轮半径 70 mm。腿部每轴缩放 0.25、0.50、0.75 rad，分腿按 FL、FR、RL、RR 顺序，PD 为 80 / 4，限幅 32 N·m。后轮只有 0.5 N·m·s/rad 阻尼。Newton 每策略步实测采样 10 次。独立 MuJoCo 验证读取参考包，训练仅读取本地 USD。
- M1 的 rom.py、force_planner.py、validate_rom.py 在质心位置、速度、质心角动量与两轮角速度构成的 11 维状态上积分。轮速使用隐式更新。120 个 2 ms 离线步与参考积分最大绝对差 5.7×10⁻¹⁴。四足静载合计 158.83 N，任一对角组单独静态平衡均无解。分配器固定次数重算力臂、投影到摩擦锥并检查关节力矩和滚动残差，无法保证全局最优。
- M2 的 foothold.py、plan.py、reference.py 依据相位换组。每腿 7×7 网格，保留至多 6 点，36 对中最多 4 对进入扫掠和受力求解。水平机身逆解、圆柱保守包围盒、离散扫掠和轮架阻尼预测都有近似。目标在世界系锁定，使用五次 Bézier，目标无解不发虚假接触力。
- M3 的 tasks、runtime.py、rewards.py 分别处理物理、观测和 CLF。切换计划、接触模式或回合时清空 CLF 差分。M4 的 learning.py、train.py、distill.py、finetune.py 处理学习与权重传递。M5 的 evaluate.py、benchmark.py 和 course.py 处理评测和训练预算。

### 同一快照的三种左前脚落点

平地参考 PD，初始相位 0，0.20 m/s，第 4 周期的同一快照。计划初次受力节点均为 260 ms。最低代价选中 −30 mm。下表的实测列来自分别执行三种参考关节轨迹，未对计划载荷做反馈跟踪。

| 横向偏移 mm | 计划法向 N | 首触 ms | 首触法向 N | 240 ms 质心误差 mm | 足中心绝对误差 mm | 压力中心绝对误差 mm |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 17.95 | 350 | 33.40 | 15.26 | 18.41 | 30.33 |
| −30 | 18.76 | 304 | 17.41 | 15.42 | 20.28 | 30.63 |
| +30 | 17.17 | 374 | 64.65 | 15.07 | 19.36 | 9.14 |

24 个快照共 72 个候选均通过参考受力约束。240 ms 的质心误差均值和 P95 分别为 14.83 / 16.48 mm，相位表为 2.02 / 2.97 mm，匀速为 28.81 / 31.41 mm。计划触地平均早 71.72 ms。落地至少 100 ms 后的首个对照节点，规划误差均值 48.30 mm，最差 60.83 mm，出现在相位 0.5、0.21 m/s、第 5 周期、+30 mm。平地名义轨迹上相位表明显更准。48 对偏移试验的相对位移误差 P95 为中心 4.52 mm、压力中心 23.31 mm，72 次绝对误差 P95 分别是 23.29 mm、33.37 mm。

### CPU 学习与失败样本

Isaac Lab 3.0.0、Newton 1.6.1、Warp 1.17.0、MuJoCo Warp 3.12、RSL-RL 5.5.1、PyTorch 2.11.0+cpu。专用测试集 61 项通过，CUDA 对照 1 项跳过。旧版 mjlab 套件独立运行。表中是 64 环境单次空场更新，计采样和更新，不含启动、写权重。梯度为各小批次裁剪后动作均值网络梯度范数的均方根。

| 任务 | 教师 | 蒸馏 A | 蒸馏 B | 微调 A | 微调 B |
|---|---:|---:|---:|---:|---:|
| CPU 秒 | 5.11 | 15.14 | 13.54 | 3.51 | 3.64 |
| 梯度 | 0.756 | 0.039 | 0.038 | 1.000 | 1.000 |

五个存档已各自加载评估。布局 301、4 件玩具、每相位上限 900 步，教师一次更新后在第 881 和 877 步向后越界，0/2 到达。蒸馏 B 一次更新后在左右开口相位 0 分别于 30 和 38 ms 用左前足撞到近端挡板。真实落足尚未达标。建议先检查起步方向、无解比例与漏步，持续训练到空场稳态后再转移教师权重。

## 6 · 教师 PPO 数值异常后的检查与续训

在仓库根目录使用原 Isaac Lab 环境。将 `T1_ASSET` 指向原训练使用的 USD，必要时设置 `T1_PLANC_PYTHON`。恢复入口只支持本分支的教师 `latest.pt`。以下示例先检查，再启动 50 轮短跑。

```bash
RUN=runs/your-teacher-run
bash planc_ppo.sh recover --from-run "$RUN"
bash planc_ppo.sh recover --from-run "$RUN" --run --iters 50 --save-every 5 --device cuda:0
```

- 未指定 `--from-run` 时按 `runs/*/metrics.jsonl` 最后一行筛选，默认 `--last-iteration 538 --match-envs 2048`，只接受唯一匹配的教师任务。轮次以检查点内的 `iteration` 为准，可能早于最后一行日志。
- 默认检查 Actor、Critic、归一化器和 Adam 状态。当前存档损坏时只允许自动回退到原实验记录的 SHA-256 完全一致的上游存档。可用 `--resume PATH` 显式指定可信的同资产教师存档，显式指定失败会终止。
- `--run` 会重建场景，使用原环境数量和任务配置，在 `runs/recovery-*` 写入新存档和 `recovery.json`。诊断默认参数为 `--lr 1e-4 --std-min 0.02 --std-max 0.25 --entropy-coef 0`。加载 Adam 后再设置学习率。旧存档未完整记录运行时的探索设置，继续使用自定义配置时需通过参数传入。
- 检查采样、回报、优势、策略概率比、Adam 更新前的全部梯度和更新后的参数。发现异常会中止当前更新并在新目录记录 `failure.json`，不会用零替换异常值。未触地样本预留的空误差不参与训练张量检查。额外检查会增加同步开销，适合诊断短跑。
- 普通 `train` 入口保持原行为。重复恢复时请显式指定最新的恢复目录。
