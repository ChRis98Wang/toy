# V5 Direct · 单机 1 / 2 / 4 / 8 卡 PPO

这条路径从随机参数启动 compact K-Trajectory-V5。无教师、旧模型或模仿目标。使用已有的 `distill.sh v5-direct`、每卡独立 Isaac Lab 场景和同步 PPO。每台机器单独启动一次，两台机器应使用不同输出目录。无需再套 `torchrun`。

[安装、单卡和分布式验收](AGENT_HANDOFF.md) · [V5 模型、风险和课程](V5_DIRECT.md)

在仓库根目录使用已配置的 Isaac Lab 3.1 Python，并在本机提供有权使用的简化模型 `assets/t1.xml`。仓库不分发机器人资产、权重或日志。先用 `--plan` 核对分配。正式运行只选择已分配的空闲物理卡，每次指定新目录。

```bash
export PY="$(command -v python3)"
bash distill.sh v5-direct --gpus 0,1,2,3,4,5,6,7 --num-envs 1024 --plan

bash distill.sh v5-direct --gpus 0 --num-envs 1024 --iters 50000 --out runs/v5-direct-1
bash distill.sh v5-direct --gpus 0,1 --num-envs 1024 --iters 50000 --out runs/v5-direct-2
bash distill.sh v5-direct --gpus 0,1,2,3 --num-envs 1024 --iters 50000 --out runs/v5-direct-4
bash distill.sh v5-direct --gpus 0,1,2,3,4,5,6,7 --num-envs 1024 --iters 50000 --out runs/v5-direct-8
```

以上训练命令任选一条。**仅 V5 Direct 把 `--num-envs` 解释为全机总数**，默认 1024。显式按卡指定时改用 `--envs-per-gpu 128`，两种参数互斥。其他历史入口保持原语义。每卡 `--batch-envs 32` 只切分回放，所有卡每轮合做一个 Adam 更新。

| 卡数 | 每卡环境 | 全局环境 | 每轮采集步数 | 最多 PPO 样本 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1024 | 1024 | 131072 | 78592 |
| 2 | 512 | 1024 | 131072 | 78592 |
| 4 | 256 | 1024 | 131072 | 78592 |
| 8 | 128 | 1024 | 131072 | 78592 |

查看 `runs/v5-direct-8/metrics.jsonl` 和 `rank-XX/worker.jsonl`。到达率以确定性通道的完成回合为准。正式验收需检查零 IK、真实接触和独立评估。以下保留其他实验历史说明，V5 Direct 无需执行其中的教师训练、蒸馏或迁移步骤。

---

## V4 · 单机两卡同步训练一个学生

[Teacher V2 #5000 启动与验证](K_V4.md) · [整段摆腿风险引导与梯度](docs/T1_V4_Full_Swing.html)

# T1 · K-Trajectory-Risk

[V3 蒸馏、同点双轨迹物理验证、独立 PPO 对照和 ONNX 导出](K_TRAJECTORY_RISK.md)

一个共享预测器为每条腿的五个位置和两种摆法分别输出三项玩具风险。新入口默认 compact，保留六层 Transformer-XL、200 槽视觉记忆和八帧落足安全图。先做蒸馏。独立干预验证通过后才能启用离散动作偏好。已有入口与存档沿用原规格。

# T1 · 前方方形布局与学生回放

新增的学生训练、RL 微调和直接 RL 共用前方 2.20 m 见方的玩具区。X 从 0.70 到 2.90 m，Y 从 −1.10 到 1.10 m。标准起点为 −0.45 m，助跑起点为 −0.95 m。16 × 16 格无放回抽样，格内抖动，外缘留在格内。首排远离脚边，后排可能相互遮挡。终点、时限、玩具接触判定和随机域保持原设置。相同数量的玩具密度增加约 18.2%，请把新旧布局的成绩分开。

旧存档默认保留原场地。K 混采蒸馏与 RL 首次迁移时在原续训命令加 `--front-square`，保留原配置、优化器和轮次。K-Motion 清空旧场地的晋级统计。使用原训练目录中的 latest.pt，等原进程保存并退出后执行。新存档会记住新场地。Play 和 eval 可用 `--front-square` 或 `--no-front-square` 显式覆盖。

```bash
# 先设 PT 为学生存档路径，GPU 为空闲卡号。MESH 沿用原模型设置。
mesh=()
if [[ -n "${MESH:-}" ]]; then mesh=(--robot-mesh-dir "$MESH"); fi
CUDA_VISIBLE_DEVICES="${GPU:?}" bash distill.sh play --checkpoint "${PT:?}" \
  --front-square --random-layout --toys 80 --start-mode mixed \
  --camera top --tof --full-dr --once "${mesh[@]}"
```

每次启动抽一张图。用 `--seed 31871` 替换 `--random-layout` 固定布局。空格开始，V 切换镜头，T 切换深度面板，R 在同一布局重置。方形线只显示在查看器中。无桌面可加 `--headless --steps 50 --dump-tof /tmp/toy-first.npz`。

### 看学生预测，再核对实际触地

Play 默认将网络图叠在地面上。N 切换地面图，T 切换右侧面板，M 单独打开几何证据，X 切换几何禁落点。几何层默认隐藏，显示开关不会改变学生输入、记忆或动作。空格暂停或继续，右方向键单步。

* 带足底标签的学生（如 K-Footholds V2）显示 **NN SAFETY**。每格表示给定在此触地，足底或轮胎不碰玩具的预测概率。绿色高、红色低、灰色未知。这里不判断整腿、轴壳、可达性或全程是否轻碰达标。V2 显示最近一次交付的 64×48 图，用学生估计的相对运动将它画回地面。
* 仅有距离监督的学生显示 **NN TOY PROXIMITY**，红色近、绿色远。逐腿 120 ms 接触和重碰预测单独显示。缺少网络图时不会用几何点代替。加 `--require-safety-map` 可在载入时拒绝没有落足安全概率的存档。

```bash
CUDA_VISIBLE_DEVICES="${GPU:?}" bash distill.sh play --checkpoint "${PT:?}" \
  --front-square --toys 80 --seed 31871 --full-dr --camera top --no-paused \
  --network-map --require-safety-map --pause-on-miss "${mesh[@]}"
```

**TOUCHDOWN CHECK** 与 eval 共用判定。先保存控制前最新交付的预测，再用该步物理仿真的实际足端位置查格。离地后首次表面接触超过 0.5 N 才算一次触地，只有同一控制步足底或轮胎接触玩具超过 0.5 N 才算踩中。普通地面力只标记触地。只用当前或此前九步内的图，跨回合、数值故障、格外或未知位置不打分。图的覆盖率会影响可评分样本量。

白圈标出最近一次可评分触地在当时预测图中的位置。多腿同时触地均计分，面板优先展示预测很安全却踩中的例子。`--pause-on-miss` 在预测安全 ≥90% 却踩中时冻结该步动作前的画面，空格继续。这一阈值仅用于查看。每局结束的 `landing_check.safety_bins` 给出各档数量、踩中次数、平均预测和实测安全率，`sole_field_brier` 越小越好。零样本没有准确率。对照只覆盖真实踩过的格子。

无窗口时去掉 `--pause-on-miss`，加 `--headless --dump-tof /tmp/toy-check.npz`。按 `landing_scored[t,leg]` 筛选，`landing_map_tick` 是源图下标，`landing_cell` 是其行优先展平下标。读取 `landing_safety` 和 `landing_hit` 核对预测和结果。腿序为 FL、FR、RL、RR。多布局测试可用以下命令，逐布局查看 `evaluation.json` 的 `risk_field_report` 中的 `sole_field_count`、`sole_field_observed_coverage`、`sole_field_brier` 和 `sole_field_bss`（两类都有时）。`sole_field_actual` 和 `sole_field_pred` 采用踩中概率，与安全概率互补。

```bash
CUDA_VISIBLE_DEVICES="${GPU:?}" bash distill.sh eval "${PT:?}" --front-square \
  --toys 80 --seed 31871 --eval-full-dr --num-envs 128 --layouts 10 \
  --out "runs/sole-check-$(date +%Y%m%d-%H%M%S)" "${mesh[@]}"
```

```bash
# K 为原 K 学生训练目录。下面使用 2560 个环境、128 步、初始种子 31517 的原配置。
CUDA_VISIBLE_DEVICES="${GPU:?}" bash distill.sh resume --resume "${K:?}/latest.pt" \
  --front-square --preset trot-precision-sync --fast-distill \
  --num-envs 2560 --steps 128 --seed 31517 "${mesh[@]}"

# 单头和三头对照各用本组 RL 原目录和四个物理卡号，GPUS 用逗号分隔。
cmd=(bash distill.sh rl-finetune "${RL:?}/latest.pt" --resume --front-square
     --out "$RL" --gpus "${GPUS:?}" --num-envs 640 --batch-envs 32
     --iters 5000 "${mesh[@]}")
"${cmd[@]}" --plan
# 核对 source_sha256、front_square_from 及预检配置后，执行 "${cmd[@]}" 开始续训。
```

## 学生 ONNX 离线导出

在原 Toy Python 环境及相同的 T1 XML 下执行。支持 K-Motion Concat、Full、K-Footholds V2 和 K-Trajectory-Risk V3。V3 默认两张图引用同一份 weights.bin，请保留完整导出目录。输出到新目录。原模型权重和训练进程不受影响。

```bash
python -m pip install onnx onnxruntime
PY="$(command -v python)" bash distill.sh export-onnx "${PT:?}" --out "${BUNDLE:?}" --ticks 1050
```

单机器人、FP32、opset 18。每拍只运行一张图。新曝光使用 fresh.onnx，其余时刻用 hold.onnx。随包的 onnx_runner.py 处理 ToF 光轴深度、帧龄、记忆、相位和上一拍指令。50 Hz 调用 OnnxStudent.step，输出 12 个绝对关节目标角（rad）。回合边界 reset。关节顺序、状态宽度、图校验值和与 PyTorch 的连续帧误差在 manifest.json 中。仅用于离线推理，没有电机接口，未验证 RKNN 和板端时延。

# T1 · Toy 学生 RL 微调对照

[单头与三头 Critic 技术报告、独立网络图和训练命令](docs/T1_Toy_Risk_Critics.html)

建议从同一份冻结的 K-Motion-Full 蒸馏快照开始。A、B 都用相同的动作前特权状态和逐腿玩具碰撞预警监督。A 预测总价值，B 用共享主干分别预测导航、跌倒、玩具接触的折扣回报。每组四卡同步训练一个学生，5,000 轮，保留完整物理和视觉随机域。未指定选项的原有训练仍使用原 Critic。

两组可使用同一个 `--adv-weights 导航 跌倒 玩具`，默认 `1 1 1`。三个系数须为有限正数。示例把玩具项调到 1.25，作为待验证的设置。玩具项同时包含轻碰达标奖励和实际碰玩具的代价，平地着地力不算玩具碰撞。单头先给三项回报加权再算 GAE。三头各自拟合原始分项，计算 GAE 后加权求和。两组都只在合成后跨卡标准化一次，优势不回传梯度，预测辅助损失的系数保持原值。日志中 `ppo_reward` 保留原口径，`ppo_weighted_reward` 给出实际优化的每步奖励。配对脚本会核对训练配置和逐轮权重。旧存档沿用等权，同一训练中不能换权重。

在同一提交的工作目录执行。将 SRC 设为原始蒸馏快照的绝对路径，SHA 设为两台机器共同核对的 SHA-256。若原模型需要网格，另设 MESH。按各自空闲卡号调整示例。默认只做预检，单独给每条启动命令追加 `--run` 才会开始训练。

```bash
bash tools/run_critic_ab.sh A "$SRC" "$SHA" 0,1,2,3 runs/critic-A --adv-weights 1 1 1.25
bash tools/run_critic_ab.sh B "$SRC" "$SHA" 4,5,6,7 runs/critic-B --adv-weights 1 1 1.25
# 在能同时读取两组主日志和 rl.json 的位置执行
python tools/compare_rl_critics.py runs/critic-A runs/critic-B --last 100
```

按共同轮次和玩具密度配对的训练指标仅用于诊断。最终比较用两组相同的留出布局和确定性学生。新增特权价值权重只随训练存档保存，不输入部署策略。

---

# T1 · 同状态多落点物理监督 V2

[技术报告、网络图与物理对照结果](docs/Toy_K_Parallel_Footholds.html) · [上一版本 89bd049](https://github.com/ChRis98Wang/toy/commit/89bd049afbbb1c67430e22635bb8930c1245edb4)。本次只更新本分支的一个训练入口。下方旧版记录仅供追溯。

- 一张足底安全图进 8 槽记忆。每个新深度帧预测 64 × 48 格，每格 20 mm。每条腿查询中心和前后左右各 45 mm 的五个目标，用 5 × 5 邻域反映执行偏差。未知格单独屏蔽。
- 每个目标另算一个当前整腿碰玩具概率，覆盖接下来 200 ms 内的摆动和支撑，后轮包括轮胎与轴壳。只在摆动前半段向逐腿 Transformer 提供动态值。学生直接输出 12 个关节目标。Play 与 Eval 只由学生控制。
- 每轮至多 64 个同状态组，每组原动作与重复各一路，另有 5 个目标 × 2 种弧线。训练中的试验只提供监督。按真实首承重位置训练足底图，按尝试目标训练整腿风险。两种弧线共用一个概率，地面反力只用于定时，碰玩具须超过 0.5 N。动作梯度在两个概率处截断，图和整腿网络分别学习。
- CPU 物理与组件验证支持检查这一假设。理想可见单方块测试中，跨区域 Brier 为 0.265，按腿常数为 0.290。真实 ToF 与闭环收益尚未验证。暂只跑一张空闲卡。

## 电脑 Agent 执行

在原 Toy 仓库、原 Isaac Lab 3.1 环境中执行。先设置 GPU 为空闲物理卡号，TEACHER 为已验证的 Trot Precision 第 24361 轮 96 玩具原始权重路径。若之前设置了 MESH，继续使用相同目录。脚本新建独立工作目录，保留原分支和所有任务。学生从零开始，不载入任何旧学生。沿用 2560 环境、128 步、deploy 和 ToF v25，最多额外 768 个短时物理世界，显存需要训练机确认。目标 50000 轮，保留存档，无强制停训评估。

```bash
set -euo pipefail
TEACHER="$(realpath -e -- "${TEACHER:?指定教师 pt}")"
export TEACHER
export GPU="${GPU:?指定一张空闲物理卡}"
if [[ -n "${MESH:-}" ]]; then MESH="$(realpath -e -- "$MESH")"; export MESH; fi
test -s assets/t1.xml
git fetch --no-tags origin experiment/toy-distill-k-parallel-footholds
work="$(mktemp -d ../toy-k-paired-XXXXXX)"
git worktree add --detach "$work" FETCH_HEAD
ln -s "$(realpath -e assets/t1.xml)" "$work/assets/t1.xml"
cd "$work"
export OUT="$PWD/runs/k-footholds-v2-$(date +%Y%m%d-%H%M%S)"
bash tools/train_k_footholds.sh
bash tools/train_k_footholds.sh --run
```

第一条 bash 只做预检。第二条才检查空闲卡并在后台启动。核对 `$OUT/full/manifest.json` 中 `parallel_footholds` 为 `path_toy_sole_leg_v2`。启动后检查日志与有效监督数。CPU 预检不验证 GPU 内存与求解器。

```bash
tail -n 20 "$OUT/full/train.log"
python tools/k_training_check.py "$OUT/full/train" --last 300
```

重点检查 fork_eligible、fork_aa_mismatch、fork_live_mismatch、fork_groups、fork_multi_cell_groups、fork_leg_count 与分腿读图覆盖率。持续无有效组或复现偏差持续出现时，先查相位、求解器、延迟和状态复制。fork_path_changed 只说明两条弧线结果不同。用同一冻结学生在同布局比较整腿输入置中、地图打乱和完整模型，观察每米碰撞、后轮重碰、轻碰达标、到达和跌倒。报告给出了命令和口径。

## 恢复与可复现检查

唯一的新训标志是 K-Motion Full 的 `--parallel-footholds`。旧写法中额外的 `--action-risk-multistep` 会被忽略。V2 不再创建训练专用十步动作观察器。原 V1 断点按原结构恢复，不会升级为 V2。以下恢复命令只用于本次新任务退出后，在上方工作目录和相同环境变量下运行。

```bash
mesh=()
if [[ -n "${MESH:-}" ]]; then mesh=(--robot-mesh-dir "$MESH"); fi
CUDA_VISIBLE_DEVICES="${GPU:?}" bash distill.sh resume --preset trot-precision-sync --fast-distill \
  --num-envs 2560 --steps 128 --seed 31517 --resume "$OUT/full/train/latest.pt" "${mesh[@]}"
```

复现实验需要原 T1 私有 MJCF、PyTorch、MuJoCo Warp 和 pytest。

```bash
export PYTHONPATH="$PWD/student:$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -qs student/forget_me_not/t1/test_path_*.py student/forget_me_not/t1/test_fork_*.py
python tools/probe_foothold_paths.py
```

---

# 以下为父分支与旧实验的操作记录

# QYRO T1 在密集玩具间精准落足

## K-Action-Risk Multistep · 真实落足安全图与整腿碰玩具

[本分支的技术报告和网络图](docs/Toy_K_Action_Multistep.html) · 基于单步 Action-Risk `af0bbe5`。启动只用本节。保留其他分支和正在运行的任务。

- 绿色表示落在此格时，脚底或轮底避开玩具的预测概率较高。灰色表示无有效观测。每格 4 cm，32 × 24。地图只监督真实新着地时所在格，未落足的格不填负例。它不判断关节可达性或轴壳净空。
- 另外预测 40、80、120、200 ms 内压到玩具与压到玩具超过 60 N 的概率，包括持续支撑或滚过玩具。原整腿预测继续看足端、轮胎、轴壳、小腿和上段碰到玩具。地面反力全部排除，只帮助找新着地时刻。
- 学生直接输出 12 个关节目标。学生控制路径先预测安全图，按新帧写入独立 8 槽整图记忆。4 头 Landing Transformer 逐腿查询历史，结果经空间投影进入门控动作头。视觉主干仍保留 6 层 Transformer-XL。控制梯度更新读头与查询，在概率图和记忆读数处截断。10 步动作响应头保留在训练断点内，观测阶段与学生梯度隔离。Play、Eval、student.pt 不调用该头。仅验证通过的独立分叉允许冻结头参与训练。

### 1 · 一张空闲卡从零开始

在原仓库根目录激活 Isaac Lab 3.1 环境，设 `GPU` 和本机原始 Trot Precision #24361 的 `TEACHER` 路径。如使用机身视觉网格，设 `MESH` 为原 STL 目录。默认 2560 个环境，可按同机显存设置。去掉 `--run` 可做 CPU 预检。只用教师权重，勿从旧学生恢复。原物理和 ToF v25 随机域保持。连续训练到 50000，保存断点，未插入强制评估。

```bash
set -e
TEACHER="$(realpath -e "${TEACHER:?请指定 Trot Precision 24361 的 pt 文件}")"
mesh=()
if [[ -n "${MESH:-}" ]]; then mesh=(--robot-mesh-dir "$(realpath -e "$MESH")"); fi
test -s assets/t1.xml
git fetch origin experiment/toy-distill-k-action-risk-multistep
git worktree add --detach ../toy-k-multi FETCH_HEAD
ln -s "$(realpath -e assets/t1.xml)" ../toy-k-multi/assets/t1.xml
cd ../toy-k-multi
OUT="$PWD/runs/k-sole-$(date +%Y%m%d-%H%M%S)"
echo "$OUT"
python tools/mix_k_six.py --motion-k --action-risk-multistep --variants full \
  --teacher "$TEACHER" --teacher-iteration 24361 --teacher-toys 96 \
  --num-envs 2560 --until 50000 --seed 31517 "${mesh[@]}" \
  --gpus "${GPU:?请指定一张空闲卡}" --out "$OUT" --run
```

### 2 · 只读检查与纯学生回放

使用同一工作树，保留原 `OUT` 和 `mesh` 变量。回放需要图形界面和空闲的 `PROBE_GPU`。按 T 查看落足安全图。控制器的 `foothold_safety()` 返回安全概率和观测掩码，未知为 NaN。旧版本不显示这张图。

```bash
python tools/k_training_check.py "$OUT/full/train" --last 300
STUDENT="$OUT/full/train/student.pt"
CUDA_VISIBLE_DEVICES="${PROBE_GPU:?指定空闲卡}" bash distill.sh play --checkpoint "$STUDENT" \
  --full-dr --toys 24 --seed 990101 "${mesh[@]}"
```

另行执行 `bash distill.sh check-deploy "$STUDENT" --device cpu --ticks 250`。超时导致失败时，保留结果检查推理耗时，不能据此通过实机验收。

预热期看 `multi_pretrain_samples`、`sole_field_count`、`sole_field_brier`。开启 PPO 后看 `action_risk_updates` 与 `multi_base_gain`、`multi_mirror_gain`。只比较相同玩具数和随机域。抽查轮的 `action_map_mae_rad` 和 `action_map_history_mae_rad` 分别量化中和安全概率、仅保留最新槽时动作改变多少。正的预测改善还需物理验证。

### 3 · 可选的同状态物理干预

使用进入高密度阶段、有探索更新的布局边界断点，保留至少 600 轮预算。在中密度阶段可独立预先指定 24 玩具。选择未训练的种子，不重复挑图。原训练继续。

```bash
TRIAL="$PWD/runs/sole-pair-$(date +%Y%m%d-%H%M%S)"
CUDA_VISIBLE_DEVICES="${PROBE_GPU:?指定一张空闲卡}" python tools/k_action_trial.py \
  --checkpoint "$OUT/full/train/latest.pt" --out "$TRIAL" \
  --toys 80 --layouts 12 --seed 891730 --num-envs 512 "${mesh[@]}"
```

五臂为原动作、预测减险和增险，以及正反方向各半幅。原动作额外重复一次。采集错误要先排查。方向未通过时查看 `rejected.json`。只有验证通过才生成 `gate.json` 和以下同权重续训脚本，脚本不会自动运行。

```bash
GPU="${PROBE_GPU:?指定一张空闲卡}" bash "$TRIAL/control.sh"
GPU="$PROBE_GPU" bash "$TRIAL/guided.sh"
```

### 4 · 固定布局评估

把 `STUDENT` 指向冻结的学生快照。每组指定独立输出目录 `OUT`。先核对 `control_audit`，再比较到达、跌倒、可观测落点上的踩玩具率、覆盖率、整腿碰玩具、重碰和净前进。配对诊断不计入正式成绩。可另设输出目录，给评估命令增加 `--mask-k-input memory`，只屏蔽安全记忆读出的贡献。

```bash
for n in 24 48 80; do
  CUDA_VISIBLE_DEVICES="${PROBE_GPU:?指定空闲卡}" bash distill.sh eval "$STUDENT" \
    --toys "$n" --layouts 10 --num-envs 128 --eval-full-dr --eval-mix-i-dr \
    --vision-seed-mode layout --start-mode standard --seed 990101 \
    --out "$OUT/eval-$n" "${mesh[@]}"
done
```

---

# 以下为父分支与旧实验的操作记录

## 12 月 28 日更新 · K-Motion 逐腿预警与 KL 回退

本次沿用原课程、物理与视觉随机域、冻结教师和学生动作接口。已有 K-Motion 和 K-Action-Risk 可在各自分支恢复自己的完整断点。正在运行的进程不会自动更新。停止写入后保留原存档与日志，再按下文恢复。不要用六卡从零启动入口覆盖旧任务。

- 对确定性学生的 [80,120) ms 首次重碰，提高正例权重至 32 并补偿训练对数赔率。保留 5% 报警阈值。排序从单个最高分负例改为同腿、同回合有效负例的平均赔率。新日志有 `lead80_rank_version=2`。
- 按环境交叉校准误报预算。用奇数环境的负例定阈值，偶数环境验证，再互换。联合报告 `lead80_cross01_recall` 和实际 `lead80_cross01_fpr`。这项诊断仍需另用保留布局复验。
- 更新时分别检查 Actor、里程计和风险头的影响，若单独缩步几乎无效且仍超限，恢复该组提议再试下一组。接受前仍须回放验收 KL ≤ 0.02。
- 只读检查现有记录可运行 `python tools/k_training_check.py "$OUT" --last 100`。支持多个训练目录或 metrics.jsonl。比较同难度、同随机域下的 AP、基率、BSS、召回与误报，同时查看真实碰撞和到达。已有 1%、2% 阈值只作诊断。

## K-Action-Risk · 单卡动作干预实验

[技术报告、网络图与梯度路径](docs/Toy_K_Action_Risk.html) · [动作风险头](student/forget_me_not/t1/action_risk.py) · [物理配对](student/forget_me_not/t1/k_action_pairs.py) · [验证标准](student/forget_me_not/t1/action_risk_validation.py)

想回答的问题是，在同一段视觉和本体历史下，只换这一拍的关节目标，接下来 120 ms 的重碰率会不会下降。分支从 K-Motion `f1b2d3c` 建立，已合入逐腿预警 V2 和分组 KL 回退。新实验用 Full，额外训练一个动作风险头。原来的逐腿预测和 Risk Field 仍给 Actor 提供输入。新头只用于训练，部署和正式评估仍由学生独立输出 12 个关节目标。

### 执行偏差与鲁棒性

- 只用发令前已知的 12 维关节读数和上一拍下发目标计算平均绝对偏差。它包含摆腿过程中正常的跟踪滞后、测量噪声和传感器延迟，不能当成真实落足误差。保持原有物理和视觉随机化。训练时，完整探索窗口中偏差超过本轮 P75 的样本按两倍权重拟合动作风险，再归一化。原 Actor、蒸馏和 PPO 的样本权重保持不变。
- 验证用相同状态、相同延迟下的两种首拍扰动，分别为 ±1 和 ±0.5 个探索标准差。每张图再按发令前偏差分为最高四分之一和其余样本。两种幅度都要过关，高偏差组不能被总体平均掩盖。0.1 mm 只检查同一指令在恢复后的 120 ms 内能否重现净前进量，不限制学生的运动误差。
- 引导期间，偏差超过验证样本 P99 时禁用该样本的新增风险梯度，保留原学生控制与正常训练。监控 `action_risk_high_gap_samples`、`action_risk_high_gap_brier`、`action_risk_high_gap_pred` 和 `action_risk_high_gap_rate`。已启动的观察任务可以用此版本恢复，旧版配对文件不能直接授权引导。

### 第一步 · 一张空闲卡，从零训练并记录动作风险

保留正在训练的任务。在原 Toy 仓库根目录激活原 Isaac Lab 3.1 环境。设置 `GPU` 为一张空闲卡号，`TEACHER` 为 Trot Precision #24361 的可信本地权重。若原训练使用机身视觉网格，同时设置 `MESH` 为原 STL 目录。默认 2560 环境，按同机对照的环境数和显存调整。去掉末尾 `--run` 可先做 CPU 预检。

```bash
set -e
TEACHER="$(realpath -e "${TEACHER:?请指定 Trot Precision 24361 的 pt 文件}")"
mesh=()
if [[ -n "${MESH:-}" ]]; then mesh=(--robot-mesh-dir "$(realpath -e "$MESH")"); fi
test -s assets/t1.xml
git fetch origin experiment/toy-distill-k-action-risk
git worktree add --detach ../toy-k-action-risk FETCH_HEAD
ln -s "$(realpath -e assets/t1.xml)" ../toy-k-action-risk/assets/t1.xml
cd ../toy-k-action-risk
OUT="$PWD/runs/k-action-$(date +%Y%m%d-%H%M%S)"
python tools/mix_k_six.py --motion-k --action-risk --variants full \
  --teacher "$TEACHER" --teacher-iteration 24361 --teacher-toys 96 \
  --num-envs 2560 --until 50000 --seed 31517 "${mesh[@]}" \
  --gpus "${GPU:?请指定一张空闲卡}" --out "$OUT" --run
```

当前阶段连续训练，不插入独立评估。保留 deploy 物理随机化和 ToF v25。观察 `$OUT/full/train/metrics.jsonl`。教师示范预热时 `action_risk_samples=0`，交接后按学生探索动作拟合。确认 `action_risk_updates` 增长，并按密度和随机域分组看 `action_risk_base_gain` 与 `action_risk_mirror_gain`。两者都是预测诊断，物理效果仍需下一步验证。只加 `--motion-k` 则保持原版。原版存档不能直接加装新头。

### 第二步 · 单独取快照，验证动作方向

以下为一次离线仿真诊断。等课程已进入后期、有充分的 80 玩具探索样本，选定一个布局边界的快照，距离训练结束至少 600 轮。在同一工作区设好 `OUT`、原网格参数和另一张空闲的 `PROBE_GPU`。预先确定验证密度和布局种子，保留其他未见布局作最终评估。也可以在已有 24 玩具样本的中期，预先指定 24 做单独实验。

```bash
TRIAL="$PWD/runs/action-pair-$(date +%Y%m%d-%H%M%S)"
CUDA_VISIBLE_DEVICES="${PROBE_GPU:?指定一张空闲卡}" python tools/k_action_trial.py \
  --checkpoint "$OUT/full/train/latest.pt" --out "$TRIAL" \
  --toys 80 --layouts 12 --seed 891730 --num-envs 512 "${mesh[@]}"
```

脚本固定快照和教师，保存 `probe/pairs.jsonl`。相同动作重复回放先校验重碰、失败与净前进。任一检查失败就停止准备，不影响原任务。数据完整但方向检验未通过时生成 `rejected.json`，保留终端输出和原始结果，不应反复换种子挑选通过结果。只有全部通过后才生成 `gate.json` 与两份启动脚本。脚本不自动启动实验。

### 第三步 · 同权重、同训练预算的两个续训任务

两组均从同一快照续训 600 轮，可在同一空闲卡上依次运行。使用创建脚本时的本机路径与相同环境。不要移动该目录。续训仍独立保存各自的 `latest.pt` 和纯学生 `student.pt`。

```bash
GPU="${PROBE_GPU:?指定一张空闲卡}" bash "$TRIAL/control.sh"
GPU="$PROBE_GPU" bash "$TRIAL/guided.sh"
```

仅 guided 在已验证的玩具数及全物理、强视觉布局上对确定性学生加 0.001 倍风险项，最多覆盖 600 轮中的合格样本。检查累计 `action_risk_guided_samples` 大于 0，以及 `action_risk_greedy_kl_after` 与 `ppo_guard_kl_after`。若没有合格样本，这个 A/B 无法判断效果。分叉后的课程可能随各自表现变化，另用同一批独立固定布局做纯学生评估，比较到达、轻碰、每米碰撞、峰力、跌倒、出界和净前进。配对诊断结果不能算作 Play 或 Eval 成绩。

---

以下为基础 K-Motion 原有说明。启动本实验只需上面的单卡命令。

## K-Motion · 预测、动作与续训

[各分支网络图、动作检查与训练说明](docs/Toy_K_Motion.html)（本地打开 HTML） · [动作融合层](student/forget_me_not/t1/k_motion.py) · [课程判定](student/forget_me_not/t1/k_motion_course.py) · [KL 回放](student/forget_me_not/t1/k_guard.py)

新开关 `--motion-k` 只用于新学生。沿用冻结的 **Trot Precision #24361，96 玩具**，用它提供示范和标签。学生从随机初始化开始，保留 deploy 和 ToF v25。控制器只用自己的传感器、相对任务指令和预测，在 50 Hz 直接输出 12 个关节目标。之前的学生可按原版本继续运行。不要用旧学生的 latest.pt 启动 K-Motion。

### K-Motion 先看预测是否影响了动作

继续原任务即可。本分支恢复的旧 K 和 K-Motion 都会记录动作对照，梯度投影和历史 KL 复核仅用于 K-Motion。K-Pure 的预测不接动作头，风险标签可以在训练时更新共享特征，部署时可以裁掉风险头。其余输入按读入位置分别检查。旧日志可以直接查看已有的预警指标，缺失的关节对照值无法从汇总数字还原。

在有日志的机器执行以下只读命令。传入一个训练目录或多个 metrics.jsonl 路径，按文件、输入、梯度设置、玩具数和物理/视觉随机域目标分组，默认跳过 Pure。每个指标独立取逐轮中位数。不要把不同训练阶段、地图种子和教师版本当成配对结果。

```bash
python tools/k_motion_readout.py "${OUT:?指定已有 K 训练目录}" --last 1000
```

| 关心的问题 | 读法 |
| --- | --- |
| 时间预测有没有信息 | 在确定性学生、同腿前 80 ms 无接触的有效窗口里看 [80,120) ms 首次重碰。比较 AP 和正例率、BSS 和误报率 ≤1% 时的召回。固定阈值仍用 5%。120 ms 累积重碰 BSS 是另一项指标，覆盖全部学生实控。 |
| 地图有没有信息 | `probe_map_skill` 和 `probe_wheel_skill` 是当前可见有效格上的 1 − 模型平方误差 / 常数基线平方误差。基线取同批标签均值。普通图和整轮图分开计算。没有变化的标签不报分。它们衡量几何标签拟合，不能证明未来碰撞减少。 |
| 动作头用了哪条输入 | 遮挡单条通道后，比较同一段记录上限幅后的 12 关节目标。命令输出 mrad，原始 `action_*_mae_rad` 记录 rad。先看 `action_probe_replay_max_rad`，若效应和回放误差同量级，不能据此确认使用。 |
| 何时改变动作 | `action_*_prehard_rad` 和 `action_*_negative_rad` 按同一条腿的三个关节分开统计，正例是上述首次重碰，负例是同一判定口径下的其余有效腿窗。无正例则留空。对照在固定观测、历史槽位与实际轨迹上进行，不能推断重新执行后的碰撞变化。 |
| 是否改善运动 | 在相同布局和扰动的纯学生固定评估中，结合到达率、跌倒、每米碰撞、后轮重碰和峰力判断。训练中的输入遮挡只回答动作依赖性。 |

Full、Lead-Space 分别记录 time（逐腿时间输入）、hard（仅重碰通道）、field（仅局部概率和梯度，保留支持证据和时间输入）。Lite、Lead 读时间，Space 读局部地图。Concat 读 history 和 history_hard。Map-Concat 读 map。Wheel-Risk 分开记录 map 与 wheel，始终保留覆盖率。Memory 的 writes 只移除本次采样内写入的预测，原有历史不变。嵌套通道的变化不能相加。

### 梯度和 KL 检查

- 默认 `shared`。风险值输入动作头时截断，风险监督仍可训练共享记忆。风险头单独裁剪梯度、调整步长并保留 Adam 历史。预警排序仅在同一回合、环境和腿中配对，不跨重置。
- 进程第一次更新、K-Motion 实际交接后的首次联合更新，以及与第 501 轮相隔 101 的整数倍时抽查。同一次更新最多抽取 16 条含确定性学生的环境记录计算动作变化，同时在整批数据上累计控制、逐腿预测与风险图的共享梯度。抽查额外消耗计算，沿用训练中的数据，不起额外模拟器。
- `temporal_control_projection`、`field_control_projection` 和 `risk_control_projection` 分别为逐腿、地图与二者合计的梯度向控制梯度投影，再除以控制梯度长度。−0.2 表示沿控制方向抵消了 20% 的原始梯度。它是裁剪前、Adam 预处理前的局部量。结合对应 `*_control_cosine`、`*_control_norm_ratio` 和实际表现，只有同档多窗持续冲突才考虑减弱回传。
- 每轮有 PPO 样本时全量检查缓存 KL。抽查轮额外取最多 8 条有探索动作的环境记录，沿固定传感器序列重建历史、里程计、风险和读写。检查 `ppo_rebuilt_kl_before` ≤ 1e-4，接受更新要求缓存与重建的平均 KL 都 ≤ 0.02。抽查不能保证未采到的环境也满足阈值。6 次重试均失败就恢复参数与 Adam 状态并报错。
- `isolated` 与 `partial` 只是 Full 的可选训练诊断开关，分别让两项风险监督回传到共享记忆的梯度为 0 和 10%。两者都保留风险输入及风险头自身的监督。没有加入默认启动队列，原任务无需切换。启动器需显式指定 `--motion-k` 和对应变体，续训从存档恢复原设置。

### K-Action-Risk 中断后恢复

拉代码不会更新运行中的 Python 进程。仅在同一任务已经停止后，在其独立的 K-Action-Risk 工作区恢复。CKPT 指向原 train/latest.pt，GPU 指定空闲卡，网格路径沿用原 MESH。旧 K-Motion 的优化器状态会迁移到共享模式。其他旧版 K 存档仍按其原配置恢复。

**首次交接的兼容规则**　更新前的 K-Motion 存档若在第 500 轮及以前，保留未结算计数，从已保存证据继续，旧版未记录的整窗成绩不补算。从旧 #500 恢复时，最快 #901 联合更新。旧 #501 及以后的存档保留已经开启的 PPO，跨越旧交接点的混合窗口标记为 `legacy_split`，不拿来晋级。新版在任一轮恢复，继续原阶段、连续通过数和未完成窗口。

```bash
set -euo pipefail
test "$(git rev-parse --abbrev-ref HEAD)" = experiment/toy-distill-k-action-risk || test "$(git rev-parse --abbrev-ref HEAD)" = HEAD
git fetch origin experiment/toy-distill-k-action-risk
git merge --ff-only FETCH_HEAD
CKPT="$(realpath -e "${CKPT:?指定原 K-Motion train/latest.pt}")"
test -s "$(dirname "$CKPT")/frozen_teacher.pt"
read -r N STEPS SEED < <(python - "$CKPT" <<'PY'
import sys, torch
cfg = torch.load(sys.argv[1], map_location="cpu", weights_only=True)["config"]
if cfg.get("motion_k") != "motion_v1" or not cfg.get("action_risk"):
    raise SystemExit("需要原 K-Action-Risk 存档")
print(cfg["num_envs"], cfg["steps"], cfg["seed"])
PY
)
geom=()
if [[ -n "${MESH:-}" ]]; then geom+=(--robot-mesh-dir "$(realpath -e "$MESH")"); fi
CUDA_VISIBLE_DEVICES="${GPU:?指定原任务可用卡}" bash distill.sh resume --resume "$CKPT" \
  --preset trot-precision-sync --fast-distill --num-envs "$N" --steps "$STEPS" --seed "$SEED" "${geom[@]}"
```

### 提前预测

[共享逐腿预测头与排序损失](student/forget_me_not/t1/k_motion_forecast.py) · [提前预警标签与诊断](student/forget_me_not/t1/lead_warning.py)

保留原有四个预测窗口和 5% 提前预警阈值。每条腿单独读关节状态、步态、分足空间证据和地图局部梯度，共享解码器修正接触、重碰和时序预测。仅在确定性学生中，用同一环境同一回合同一条腿有效负例的平均赔率做排序训练。新增 `lead80_rank_loss`、`lead80_recall_at_fpr01` 和 `lead80_fpr_at_fpr01`。后两项来自同批分箱扫描，正式对比同时报告固定阈值召回、误报、精确率、AP、BSS 和真实重碰。通过 `python tools/audit_k_kl.py --motion-k` 复现十种输入与两种梯度设置共十二组 CPU 合成单步检查。

### 六卡从零启动（仅新任务）

在训练机原 Toy 仓库根目录，激活原 Isaac Lab 3.1 环境，`TEACHER` 指向已验证的 #24361 文件。若原训练启用了机器人视觉网格，`MESH` 指向同一 STL 目录。以下命令使用独立工作区，GPU 必须空闲，原任务和存档均保留。删掉末尾 `--run` 可只做 CPU 预检。

```bash
set -e
TEACHER="$(realpath -e "${TEACHER:?请指定 Trot Precision 24361 的 pt 文件}")"
mesh=()
if [[ -n "${MESH:-}" ]]; then mesh=(--robot-mesh-dir "$(realpath -e "$MESH")"); fi
test -s assets/t1.xml
git fetch origin experiment/toy-distill-k-motion
git worktree add --detach ../toy-k-motion FETCH_HEAD
ln -s "$(realpath -e assets/t1.xml)" ../toy-k-motion/assets/t1.xml
cd ../toy-k-motion
python tools/mix_k_six.py --motion-k --teacher "$TEACHER" --teacher-iteration 24361 --teacher-toys 96 \
  --num-envs 2560 --until 50000 --seed 31517 "${mesh[@]}" \
  --gpus 1,3,4,5,6,7 --variants pure,full,wheel-risk,map-concat,concat,lead \
  --out "runs/k-motion-$(date +%Y%m%d-%H%M%S)" --run
```

已有此工作区时，只运行最后的启动命令，沿用教师、网格绝对路径和全新输出目录。优先用三张卡可将卡号与变体同时改为 `--gpus 1,4,5 --variants pure,wheel-risk,map-concat`。2560 是每卡环境数，需核实显存。每个进程单独训练一套网络。输出目录内有 manifest.json、各组 train.log 和 train/metrics.jsonl，训练自动保存，不插入独立评估。仅同一版 K-Motion 中断恢复使用本组 train/latest.pt，恢复时不传 `--motion-k` 或 `--fresh-k`。

### 先看哪些指标

- 学习率前 500 轮从 1e-4 降至 3e-5，延长预热期间维持 3e-5。跟踪 actor_lr_proposed、learning_rate、odo_lr_effective、ppo_exact_kl_after 和 ppo_rebuilt_kl_after 区分提议值与实际接受的更新。
- 预热期间教师示范 80%、确定性学生 20%、PPO 0%。每 25 轮换布局，12 布局一窗，4、8、12 玩具各 4 张。每张图至少 256 个已结束的确定性学生回合且无数值故障。按布局等权平均，到达 ≥70%、跌倒 ≤10%、出界 ≤20% 必须同时满足。缺失、样本不足、有故障或未通过均中断连续计数。保持原物理与视觉随机域。
- 连过两窗后记录 motion_decision=handoff，motion_warmup_end 为最后一轮预热，下一轮首次启用 30% 示范、50% 确定性学生、20% PPO。最快 #601，不按时间强制退出。检查 motion_stage、motion_next_stage、motion_streak、motion_low_* 和 motion_mid_*。30% 到 10% 须重新累计两窗，最早 #1501。10% 到 0% 最早 #3001，另需模仿权重 ≤0.601。末段保留至少 0.1 倍模仿权重。低中密度稳定性持续退步时恢复一档示范，最多恢复到 30%。
- 各组升档时间可不同。用同一评估脚本、布局和双全强度随机域复测 4、12、24、48、80 玩具。先看出界和跌倒，再看每米碰撞、后轮重碰、峰力和轻碰率。CPU 合成测试覆盖接口和边界，训练收益仍待验证。

---

## Stable K · 限制联合更新后的动作偏移

[两组网络与训练说明](docs/Toy_K_Stable.html) · [原有十组 K 网络](docs/Toy_T1_K_Overview.html)

仅对新训练添加 `--stable-k`。第一组验证左右后轮总成风险，第二组验证通用风险地图。保持原 deploy 和视觉 V25 随机域。启动器先检查教师和空闲 GPU，旧训练不能靠拉取代码切换优化方式。续训使用原存档自动恢复模式，无需重复传开关。

```bash
python tools/mix_k_six.py --teacher "${TEACHER:?}" --teacher-iteration 24361 \
  --out "runs/k-stable-$(date +%Y%m%d-%H%M%S)" --seed 31517 --until 50000 \
  --gpus 5,7 --variants wheel-risk,map-concat --stable-k --run
```

使用原实验的网格目录时追加 `--robot-mesh-dir "$MESH"`。省略 `--run` 只做预检。运行 `python tools/audit_k_kl.py` 可用 CPU 合成回放复查步长控制，运行 `python -m tools.audit_tof_imu_alignment` 可检查合成时序偏差。

## K-Memory · 把学生预测写进 FMN

[网络图、训练时序、单卡命令和配对评估](reports/Toy_K_Memory.html) · [写入层](student/forget_me_not/t1/policy.py) · [时序测试](student/forget_me_not/t1/test_k_memory.py)

本分支 `experiment/toy-distill-k-memory` 新增独立的 `fresh-k memory`。原六卡入口、K-Pure、随机域和已训练的存档均保留。只需另选一张空闲卡，使用和 K-Pure 同一份冻结教师 #24361 及视觉网格。学生从零开始，连续训练 50,000 轮，训练中无需停下来评估。

- 每当 ToF 新帧到达，把上一个 20 ms 控制步的 32 个预测概率经无偏置投影后加进视觉记忆。每条腿各有 40、80、120、200 ms 的接触和重碰概率。没有新帧时只更新预测、读取已有记忆。回合结束后清空该环境的记忆和暂存预测。
- paper 配置增加 8,192 个参数，保持 200 个 FMN 槽位。控制端保留预测头和它依赖的感知模块。唯一的动作头仍读取 320 维特征，直接输出 12 个目标关节角。预测里没有仿真标签或教师动作指令作为特权输入。
- 检查 `metrics.jsonl` 的 `risk_write_count` 和 `risk_write_rms`。第一轮投影为零，更新后观察是否学出非零写入。固定相同的学生存档和布局，使用双 100% 随机域分别评估正常模式与 `--mask-k-input memory`。比较后轮重碰、每米碰撞、峰力、到达率和跌倒率。写入幅度本身无法证明避碰收益。

在已准备好 T1 资产与 Isaac Lab 环境的本分支根目录，指定空闲卡 `GPU`、教师绝对路径 `TEACHER`、原评估根文件 `TEACHER_EVAL`、新目录 `OUT`。原实验使用视觉网格时传入相同的 `MESH`。

```bash
set -euo pipefail
export PY="$(command -v "${PY:-python3}")"
: "${GPU:?}" "${TEACHER:?}" "${TEACHER_EVAL:?}" "${OUT:?}"
test -s assets/t1.xml
test -s "$TEACHER"
test ! -e "$OUT"
EXPECTED_SHA=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["sha256"])' "$TEACHER_EVAL")
[[ "$EXPECTED_SHA" =~ ^[0-9a-f]{64}$ ]]
geom=()
if [[ -n "${MESH:-}" ]]; then geom=(--robot-mesh-dir "$MESH"); fi
CUDA_VISIBLE_DEVICES="$GPU" bash distill.sh fresh-k memory \
  --teacher "$TEACHER" --teacher-iteration 24361 --teacher-sha256 "$EXPECTED_SHA" \
  --out "$OUT" --until 50000 --num-envs 1024 --steps 128 \
  --profile paper --seed 31517 --device cuda:0 "${geom[@]}"
```

## Mix K · 六组关节直出，从零训练

[技术报告 v2 与六张网络图](reports/Toy_K_Direct_Actors.html) · [旧组取舍](reports/Toy_K_Direct_Actors.html#records) · [Agent 训练指令](reports/Toy_K_Direct_Actors.html#dispatch) · [六卡入口](tools/mix_k_six.py) · [动作头](student/forget_me_not/t1/spatial_actor.py) · [教师核对](student/forget_me_not/t1/test_k_teacher.py)

六个独立学生使用同一个冻结的 Trot Precision 教师、同一个种子和相同的训练布局。学生主干、动作头、里程计、价值网络与优化器全部新建，不读取旧学生的任何一轮权重。六组保留相同的训练辅助监督，比较风险和空间证据以什么形式进入动作头。FMN 记忆与当前本体编码合计 320 维。

| GPU 示例 | 模式 | 额外送入动作头的特征 | 动作头输入 |
|---|---|---|---:|
| 1 | full | 32 维累计风险和 128 维逐腿空间特征 | 480 |
| 3 | lite | 32 维累计风险 | 352 |
| 4 | pure | 无额外输入，部署时移除辅助风险分支 | 320 |
| 5 | space | 128 维逐腿空间特征 | 448 |
| 6 | lead | 24 维分时段首次越阈概率 | 344 |
| 7 | lead-space | 24 维分时段概率和 128 维逐腿空间特征 | 472 |

每条腿估计接触和重碰在 40、80、120、200 ms 内发生的累计概率。Lead 对相邻时间窗求差，保留 40–80、80–120、120–200 ms 三段。空间分支只提供局部特征，不选择落点。学生每 20 ms 直接输出 12 个关节目标，后面没有 IK、锁点、候选排序或第二个修正头。回放和学生评估均用学生指令。部署需 ToF、IMU、主动关节反馈和由 UWB 等导航数据构造的机身相对任务量，包含相对航向和倒计时。不能把原始 UWB 测距直接当作五维航点。未验证硬件控制。

### 启动六张空闲卡

**交给 4004 Agent**　六组 K 从零训练到 50,000 轮，只在终点评估。使用原 480 局评估的冻结教师 #24361，核对原 XML 和视觉网格。缺文件、校验失败或有卡占用就回报，保留所有旧任务。启动后按[回执检查](reports/Toy_K_Direct_Actors.html#receipt)核对首轮及第 25 → 26 轮。旧 E 可在本机按[独立续训说明](reports/Toy_K_Direct_Actors.html#legacy)恢复，保持原教师 #22408。

在原 Toy 工作树激活 Isaac Lab 3.1 环境，设置两个绝对路径。`TEACHER` 指向固定权重，`TEACHER_EVAL` 指向原本机评估的根 `evaluation.json`。如原实验使用机器人视觉网格，设置 `MESH` 为同一网格目录的绝对路径。旧版 `tools/mix_k.sh` 会继承旧学生，不用于这轮实验。第一段创建独立工作树并做 CPU 预检，不会启动作业。

```bash
set -euo pipefail
SRC="$(git rev-parse --show-toplevel)"
cd "$SRC"
PY="$(command -v "${PY:-python3}")"
export PY
: "${TEACHER:?请先指定原评估的教师文件}" "${TEACHER_EVAL:?请指定原评估 JSON}"
test -s "$SRC/assets/t1.xml" && test -s "$TEACHER_EVAL" || exit 1
[[ "$TEACHER" = /* && -s "$TEACHER" ]]
EXPECTED_SHA=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["sha256"])' "$TEACHER_EVAL")
[[ "$EXPECTED_SHA" =~ ^[0-9a-f]{64}$ ]]
git remote get-url origin | grep -Ei '[:/]ChRis98Wang/toy(\.git)?$' >/dev/null
git fetch origin experiment/toy-distill-mix-k
CODE="$(dirname "$SRC")/toy-k-$(git rev-parse --short FETCH_HEAD)"
git worktree add --detach "$CODE" FETCH_HEAD
cd "$CODE"
git rev-parse HEAD
ln -s "$SRC/assets/t1.xml" assets/t1.xml
OUT="$CODE/runs/k-direct-50000"
geom=()
if [[ -n "${MESH:-}" ]]; then geom=(--robot-mesh-dir "$MESH"); fi
args=(--teacher "$TEACHER" --teacher-iteration 24361 --teacher-sha256 "$EXPECTED_SHA"
      --out "$OUT" --gpus 1,3,4,5,6,7 --until 50000 --seed 31517 "${geom[@]}")
"$PY" tools/mix_k_six.py "${args[@]}"
```

核对教师轮次、摘要、卡号和保存路径后，在同一个终端运行下段命令。六卡入口按 GPU 列表顺序分配上表任务。正式启动时检查所有 GPU 的空闲状态和物理 UUID，遇到占用会拒绝启动，不会停止旧任务。六个进程独立运行，不做跨卡梯度同步，不插入阶段评估。

```bash
"$PY" tools/mix_k_six.py "${args[@]}" --run
```

- 总清单为 `$OUT/manifest.json`，每组有自己的 `$OUT/<模式>/train.log`、`train/metrics.jsonl`、`train/latest.pt` 和 `train/student.pt`。首次启动需要全新 OUT。单卡首次启动也可以用 `bash distill.sh fresh-k pure --teacher "$TEACHER" --teacher-iteration 24361 --teacher-sha256 "$EXPECTED_SHA" --out "$OUT-pure" --until 50000`，按需追加同一网格参数。
- 只恢复本次实验自己的完整断点。在同一个工作树执行以下命令，按实际模式和空闲卡号设置变量，保留原实验的种子、网格和训练目标。不能通过重跑六卡入口恢复。

```bash
MODE=full
GPU=1
geom=()
if [[ -n "${MESH:-}" ]]; then geom+=(--robot-mesh-dir "$MESH"); fi
CUDA_VISIBLE_DEVICES="$GPU" bash distill.sh resume --resume "$OUT/$MODE/train/latest.pt" \
  --preset trot-precision-sync --fast-distill --num-envs 1024 --steps 128 --seed 31517 "${geom[@]}"
```

### 教师、学生与训练进程

教师沿用 Toy 的冻结 FPM 和策略，保留训练时的归一化、步态、扇形航点、速度设置、目标前移、玩具形状和 18 秒倒计时。56 维输入含机身速度、角速度、重力、14 个关节的位置编码和速度、上一条实际下发指令的编码、相位和五维任务量。FPM 的预测中心用于查询四块 9×9 真值高程，再附加 8 维中心和 8 维落点差值，共 340 维。教师看到带反馈延迟的观测，下一步锁点按真实步前状态更新。学生特有的视觉、导航与本体扰动只加在学生侧。

每个布局的第 9 个控制步，在同一个反馈缓存上对照原版教师和快速路径的关节指令、下一步锁点。超差会在执行该步前报错，正常时本布局的 `teacher_reference_max_rad` 记录该次最大关节差。该检查验证计算路径。教师在学生偏离示范后能否纠正动作，仍需看闭环结果。

| 绝对轮次 | 教师实控 | 确定性学生 | PPO 探索 |
|---|---:|---:|---:|
| 1–250 | 80% | 20% | 0% |
| 251–500 | 30% | 50% | 20% |
| 501–1,500 | 10% | 50% | 40% |
| 1,501–50,000 | 0% | 40% | 60% |

控制权按布局分配，整回合不切换。第 500、1,500、3,000、6,000 轮的教师动作与计划模仿系数分别为 1、0.5、0.1、0，区间线性插值。学生自主轨迹同样可获得教师标签。后期保留真实冲击惩罚、风险和地形等辅助监督。训练保持 deploy 与 V25，每 25 轮换图，每 12 张图交替使用全物理 75% / 强视觉 70% 与双 100% 的组合。玩具数变化只代表布局采样。最终用固定种子和相同强随机域评估，分别报告 48、80 玩具下纯学生轻碰达标率、碰撞次数、峰力、后轮重碰、跌倒和到达率。

---

## 继承的实验入口

**渐退蒸馏与自主落足**　[六卡启动和恢复](FADE_SIX.md) · [逐个实验的技术报告](Toy_Fade_Technical_Report.html)

4 号 Single-Lock 和 7 号 I-Anchored 使用新目标，3 号与 6 号保留各自的原目标。默认入口仍按原协议运行。

### 单锁点学生

**入口为 `bash distill.sh single-lock`。** 此入口从既有 Mix I 学生分叉，只在仿真中验证动作结构。原训练入口与原检查点保持原有行为。技术方案见 [单锁点实验报告](Toy_Single_Lock.html)，下载后离线打开。

| 路径 | 原 Mix I | 单锁点 |
| --- | --- | --- |
| FMN 主干 | 基础 12 关节目标 | 保留 |
| 足端记忆 | 证据读出、直接关节修正 | 仅提供历史支持和禁落证据 |
| Risk Field 与逐腿选点 | 四腿各 49 格，足印过滤与扫掠评分 | 保留，每次起摆只锁一个点 |
| 条件动作头 | 四腿共享，按锁点修正 | 唯一的落足修正 |
| 时间风险 | 多时距预测、直接关节修正 | 保留预测与监督，跳过关节修正 |

### 从暂停的 I 续训

使用原 Isaac Lab 环境及获准的同版机器人资源。SRC 必须是暂停在完整布局边界的原 Mix I 训练存档，旁边有 frozen_teacher.pt。内部标记应为 F、conditioned、swept_v1、impact_v3。启动器校验源存档、冻结教师、机器人与优化器，在全新目录落盘后启动。普通恢复不会把已有模型改成单锁点。旧版加载器无法读取新档。

```bash
set -euo pipefail
: "${SRC:?请先将 SRC 指向原 Mix I 的 latest.pt 绝对路径}"
OUT="$PWD/runs/single-lock-$(date +%Y%m%d-%H%M%S)"
SHA=$(sha256sum "$SRC" | cut -d' ' -f1)
geom=()
if [[ -n "${MESH:-}" ]]; then geom=(--robot-mesh-dir "$MESH"); fi
bash distill.sh single-lock "$SRC" --out "$OUT" --source-sha256 "$SHA" \
  --extra-iters 100 "${geom[@]}"
```

初测 100 轮覆盖四张默认布局，检查换图、显存余量、数值与日志的 action_profile=single_lock。若需只做准备，改用 `python tools/fork_risk_map.py "$SRC" --single-lock --out "$OUT" --source-sha256 "$SHA" --extra-iters 100 "${geom[@]}"`。不要对同一 OUT 重复分叉。

保留源存档的 Adam、教师、地图、扫掠、布局预算、物理与视觉随机域。两条旧修正的参数随存档保留以维持优化器次序，前向跳过对应动作网络。第 1501 轮起教师实控为零，依然提供训练标签。原 I 第 1800 轮分叉后目标先到第 1900 轮。检查通过后可按原配置恢复到第 2400 轮，合计追加 600 轮。恢复时沿用原参数，仅修改停止轮次。

```bash
python - "$OUT" 2400 <<'PY'
import json, pathlib, shlex, subprocess, sys
out = pathlib.Path(sys.argv[1]).resolve()
cmd = shlex.split(json.loads((out / 'provenance.json').read_text())['resume'])
assert cmd[:4] == ['bash', 'distill.sh', 'resume', '--resume']
assert pathlib.Path(cmd[4]) == out / 'latest.pt'
cmd[cmd.index('--stop-after') + 1] = str(int(sys.argv[2]))
subprocess.run(cmd, check=True)
PY
```

### 纯学生检查

使用固定检查点。查看每张图的 control_audit，确认动作来源 student.act 且教师指令数为零。回放只使用机载传感链。仿真真值只用于训练标签、物理和评估统计。

```bash
bash distill.sh check-deploy "$OUT/student.pt" --device cpu --ticks 250
for n in 16 24 48 80 96; do
  bash distill.sh eval "$OUT/student.pt" --toys "$n" --layouts 10 --num-envs 128 \
    --eval-full-dr --eval-mix-i-dr --vision-seed-mode layout --start-mode standard \
    --seed 990101 --out "$OUT/eval-$n" "${geom[@]}"
done
bash distill.sh play --checkpoint "$OUT/student.pt" --full-dr --toys 80 --seed 990101 "${geom[@]}"
```

96 玩具只作额外压力测试。用相同来源、相同训练轮数、地图、种子及全随机域的原 I 作对照。原 I 还可在上述评估命令中单独或同时追加 `--ablate-foot-action` 和 `--ablate-risk`，仅关掉相应关节修正。不要用 `--foot-read off` 替代。干预结果带 override 标记，不作为原检查点的原生表现。先看 24 玩具跌倒，再看 48、80 玩具的每净米碰撞、峰力、后轮重碰与前速。独立仿真结果待测，禁止用离线检查代替实机验收。

## 原版入口

[Trot 学生混合难度蒸馏 · A/B 分支训练与回放](STUDENT_MIX.md)

**Isaac Lab 3.1 精准落足教师** 支持 `cat-waypoint-c-dr` 和 `trot-waypoint-c-dr`。参见[训练和迁移](LAB_CAT_C_DR.md)、[教师评估](EVAL_TEACHER.md)和 [Lab Play](LAB_PLAY.md)。使用独立 Lab 环境和私有模型，训练由操作者手动启动。原 Lab 预设见[对照与梯度验证](ISAACLAB_31.md)，下方 mjlab 命令仅适用于旧后端。

## 原有 mjlab 工作流

[本轮 MuJoCo 五组实验与评估命令](MUJOCO_TRIALS.md)

CUDA 计时训练默认使用 2048 个环境、1024 个 WM 起点和 4096 条想象轨迹。参见[4090 性能设置与诊断](DEPLOY_DR.md#4090-上的计时训练)。

[猫步碰撞后继续行走课程](CONTACT_COURSE.md) 由 `bash tools/contact_course.sh 预算秒数` 启动。脚本默认选择 [cat-smooth 精准落地猫步](CAT_GAIT.md)，允许摆腿越过玩具，在落地和承重时检查足底轮廓，按整回合的到达率、碰撞次数和峰值力升降难度。下文的原有 strict 命令仍会在首次超限接触时结束回合。

[四拍猫步分支的服务器训练与配对评估](CAT_GAIT.md) 使用 `--gait cat-smooth`。首碰终止和继续行走模式从头训练均默认使用新版猫步。旧的 `--gait cat` 新训命令也会启用 `cat-smooth`。回放旧权重时程序按原步态加载。

本地编辑和评测，GPU 训练。仿真使用 mjlab 的 Simulation 与 MuJoCo Warp，学习器从 [ETH TGI 的 ANYmal 四足版本](https://github.com/leggedrobotics/terrain-grounded-imagination/tree/ac75a3233f4fcdffb9d677be9d7284fb801a7619/tgi_anymal) 移植。Git 仓库只含代码和说明。先按[本地资产说明](assets/README.md)放好模型，再按[安装指南](START_HERE.md)检查环境。

`tools/contact_course.sh` 默认使用 [`deploy` 随机域](DEPLOY_DR.md) 和 `fan` 航点。可单独设置 `DR_PROFILE=off` 或 `WAYPOINT_MODE=straight` 做对照。配对评估和回放使用 `--dr-profile deploy`，省略则关闭随机化。旧版 `dynamics` 的[参数范围与完整命令](DOMAIN_RANDOMIZATION.md)包括质量、惯量、质心、关节增益、地面接触和机身扰动。

## Waypoint Cat 训练检查

```bash
read -r -p '训练预算秒数（1 至 86400） ' BUDGET
bash tools/contact_course.sh "$BUDGET"
```

新训练先做 [TGI 预热与多接触轮端建模](CONTACT_COURSE.md#预热与轮端动力学)。前 300 轮只训练 WM 和 FPM，第 301 轮开始更新策略并计入课程，第 1501 轮开始用 FPM 确定扫描中心。

[继续行走课程](CONTACT_COURSE.md)从 16 件开始，默认使用 `progressive`。按 `block_decision` 和 `block_next_toys` 核对升降级，`block_gate_result` 显示未达标原因。旧版本的计时断点不能直接用 `--resume` 接续。每次启动脚本都会创建新目录。

如需复用旧训练成果，可以用 `bash tools/contact_course.sh "$BUDGET" "$CHECKPOINT"`，其中 `CHECKPOINT` 为同一步态、同阻尼和同随机化配置的 396 维 `world_ik_v1` 存档路径。迁移 Actor 和 FPM。仅当轮端 WM 版本一致时迁移 WM，重建其余网络与优化器。从 16 件、第 1 轮重新计数，`init_iteration` 记录原轮次。相同版本的 `--resume` 按存档轮次继续。

**前 1000 次策略更新可升不降**。照常换布局和统计成绩，已结算的低分窗口不计入后续降级次数。第 1001 次策略更新起恢复原判定，以窗口结算轮次为准。查看 `block_demote_guard` 与 `block_demotion_reason`，后者记录完整窗口的信号。`low_goal` 表示到达率低于 25%。在 16 件时，`high_impact` 表示到达率高但碰撞过多或过重。实际是否降级看 `block_decision`。

| 策略更新轮次 | 步宽、相位、协同 | 落地前后目标跟踪 | 足端及小腿接近玩具 |
| --- | ---: | ---: | ---: |
| 1 至 1000 | 20% | 10% | 20% |
| 3000 | 60% | 60% | 70% |
| 5000 及以后 | 100% | 100% | 100% |

节点间线性插值。实采与想象共用系数 `gait_cost_scale`、`target_window_scale` 和 `approach_cost_scale`。五个分项记录原始均值，`weighted_aux_cost` 记录加权后每步合计扣分。原有前进、存活、落地和碰撞项的权重规则不变。

新训日志应显示 `gait_reward_version=4`、`foot_scan_side=9`、`foot_scan_spacing_m=0.025`、`foot_scan_dim=324` 和 `actor_input_dim=396`。每足先以机身系名义位置为中心，启用 FPM 后以预测落点为中心，沿机身航向覆盖 20 × 20 cm，中心和四条边都参与采样。实采与 32 步想象共用高程输入。选点的 7×7 候选和世界模型的局部接触网格保持独立。

四拍猫步的前宽、后宽和前后跨度免罚范围分别为 33.23 ± 4 cm、26.84 ± 2.5 cm 和 36 ± 9 cm。后宽权重 0.55。额外检查交接时能否保住三个支撑点，按时钟权重限制各腿能贡献的支撑量。看 `three_plus_rate` 和 `handoff_under_three_rate`，后者只统计指令要求四脚承重时实际不足三脚的比例。

四足宽度按同一帧、机身水平航向计算。训练和单回合评估报告 `front_width_cm`、`rear_width_cm`、`fore_hind_span_cm` 及对应的 `_p95_cm`。同时看 `stance_loaded_per_foot` 和 `swing_unloaded_per_foot`，顺序为 FL、FR、RL、RR。缺少对应相位时该项为 null。

前足、后轮和小腿分别提供接近玩具的梯度。每步在 25%、50%、75%、100% 处采样这些部位的扫掠轨迹。遇到障碍时加宽抬脚弧线，保留平地抬脚高度。计划落地前后最多各 80 ms 跟踪有效的锁定目标，未承重也有纠偏信号。实际落地误差超过约 12.5 cm 后保留线性惩罚。评估时同时比较无碰撞到达率、速度和步态，按相同种子、密度和起始相位配对。

## 世界坐标落足与五维终点指令

新策略每 20 ms 读取一次航点指令 `[x^h, y^h, sin(ψ_goal − yaw), cos(ψ_goal − yaw), T_remaining]`。`straight` 的目标固定在 `(3.12 m, 0 m, 0 rad)`。`fan` 依次采样世界坐标下的前方子目标，到达或越过当前子目标后更新，最后一段指向终点线。前两项是从机身指向当前航点的水平向量，转到当前航向坐标系后按向量长度限幅至 5 m。最后一项是本回合还剩多少秒，默认时限 18 s。想象轨迹从采样时刻继承倒计时，每步扣除 0.02 s。步态和速度奖励仍使用 0.20 m/s 的前进目标。

交互回放 `./play.sh` 沿用存档的航点模式。新版 `fan` 存档每局随机换路线，玩具布局和物理随机域种子独立于航点。无航点记录的兼容旧存档默认直行，可用以下命令切换到扇形场地。

```bash
./play.sh --checkpoint runs/latest.pt --training-scene --waypoint-mode fan --camera top --paused
```

绿色门是终点线，金色 `WP` 标记当前航点和目标朝向。左上角显示航点坐标、距离和路线种子。按 `N` 从起点换一条随机路线，按 `R` 用当前路线种子重播。指定 `--waypoint-seed 105` 可固定航点随机序列，`--waypoint-seed layout` 与布局种子配对，`--waypoint-seed random` 每回合重抽。指定航点种子会启用 `fan`。即使使用同一个种子，后续目标仍会随实际位姿改变。固定终点可用 `--waypoint-mode straight`。

`./play.sh --headless` 的扇形航点默认与布局种子配对。对照时固定场地模式、玩具数、布局种子、相位、步数和随机域。继续行走的存档默认记录碰撞并继续，严格存档和显式 `--limit-n 0.5` 会在接触超过阈值时终止。

1. 每腿在 7×7 个候选中排除轮廓碰到玩具或 IK 不可达的点。前足按半径 22 mm 的圆盘、后轮按沿航向的 140 × 30 mm 矩形检查，额外预留 2 mm。启用 FPM 后，预测点用于地形扫描。
2. 起摆时记录世界坐标下的实际足端、目标点及沿途所需额外抬脚高度。用贝塞尔曲线生成摆动轨迹，每步按当前机身位置和完整姿态重新求解三维 IK，检查关节和执行器限位，并用正运动学复核，几何误差阈值为 0.1 mm。此阈值只检查解算结果，实际触地精度由仿真测量。计划触地后用 80 ms 平滑切回原步态的支撑动作。后轮保持被动。
3. Actor 输出 12 维补偿，每维限制在 `[-1, 1]`。每腿的缩放 `scale = [0.20, 0.28, 0.32]` rad。将补偿叠加到 IK 参考后按物理限位得到 `q_cmd`。某腿无解时，仅该腿回退到名义步态参考加补偿。单独评估显式 Guidance 时，无解会触发 `target_blocked`。
4. 仿真和世界模型使用相同的动作编码 `(q_cmd − q_nom) / scale`，其中 `q_nom` 为同一相位的名义关节角。编码包含 IK 对名义步态的修正，可能超出 ±1。策略学习依靠想象回报和对补偿幅度、变化量的惩罚。训练不再采集 Teacher 动作标签，也不再做动作 MSE 模仿。

**权重兼容性**　首次训练请新建目录。续训或从已有权重初始化要求 `learner.action_contract = world_ik_v1` 且本体与指令共 56 维，步态和网络配置也须匹配。旧版 54 维本体与指令的存档仅用于回放和评估。

## 本机交互仿真

```bash
bash install.sh cpu
./play.sh --paused --body FL-foot
```

优先使用 `runs/strict-current/latest.pt`，再依次检查 `runs/current/latest.pt` 和 `runs/latest.pt`。可用 `--checkpoint` 明确选择。严格存档自动启用玩具接触力终止。旧存档可加 `--limit-n 0.5`。窗口左上角显示实际加载的迭代号。启动时固定模型，想换到更新的权重请重开窗口。默认强制使用布局 7 和 112 个固定玩具，所以训练处于平地阶段也可以检查密集场地。

```bash
./play.sh --training-scene                     # 使用存档当时的玩具数量和布局
./play.sh --checkpoint runs/latest.pt --seed 7  # 指定最初的短训权重
./play.sh --reference --seed 7                 # 只使用名义步态参考，关闭策略补偿
./play.sh --body RL-wheel --solo --speed 0.5   # 半速观察左后轮
./play.sh --camera top --seed 101 --toys 64    # 俯视另一个布局
./play.sh --headless --steps 50 --commands 5 --diagnostics 5
./tools/local.sh test
```

绿色终点线位于 `x = 3.12 m`，机身横向允许范围在 `straight` 下为 ±0.41 m，在 `fan` 下为 ±0.96 m。HUD 显示沿 X 轴到线的剩余距离。只有仿真返回成功才显示 `REACHED`，同一步超力碰撞仍优先判为失败。箭头只负责显示。关闭显示后，新策略仍读取五维航点指令。`--diagnostics N` 和回合末尾的 JSON 都含 `waypoint` 字段。

`./tools/local.sh play --viewer` 也会进入新窗口。旧的无界面 `./tools/local.sh play` 和 `compare` 仍默认读取 `runs/latest.pt`，可传 `--checkpoint`。脚本使用 CPU 物理仿真，Warp 初始化时可能提示找不到 CUDA 设备。窗口只负责显示，诊断图形不参与物理碰撞或策略计算。

| 快捷键 | 操作 |
| --- | --- |
| 空格、→、R、N | 暂停或继续、单步 20 ms、重播当前路线、换一条随机扇形路线。默认循环，`--once` 只运行一次 |
| V | 跟随、俯视、全景之间切换 |
| 1、2 | 开关粉色扫描中心、四足扫描点。深蓝代表低平地面，黄色代表凸起 |
| 3、4 | 开关浅绿色接触模型、世界坐标系下的接触力箭头 |
| [ 和 ] | 轮换 13 组接触部位，面板显示当前选中部位的间隙、预测载荷概率、三轴力和最近 2 秒竖直力曲线 |
| 5 | 只看当前接触组及对应腿的扫描点。选机身时保留四足扫描 |
| O、P、I | 切换本体及指令观测页和力学页、隐藏右侧面板、隐藏全部文字和面板 |
| W | 开关终点线、中心标记、机身上方指向箭头和 HUD 剩余距离。默认显示，可用 `--no-waypoint` 启动时隐藏 |
| M | 显示白色安全参考点与最近一次实际落地。绿色为精准落地，红色为碰玩具，橙色为其他偏差 |

### 如何读图

- 左侧显示 12 个关节的实际目标角，单位为弧度。S 为时钟要求支撑，C 为实际竖直力超过 2 N。每腿依次为髋外展、髋屈伸、膝。两后轮没有指令，只有被动阻尼。
- FPM 预测下一次落足相对当前足端的水平位移。世界坐标中的点先经过机身偏航角旋转，Z 值查自高度图。每个预测点周围沿偏航方向扫描 20×20 cm。所有新训练的步态每足取 9×9 个点，间距 2.5 cm。回放旧 5×5 存档时按原来的 5 cm 间距采样。右侧小图朝上为前，左侧为机器人左方。M 键显示的白色点是落地奖励使用的目标，粉色点是当前扫描中心。
- 四个末端、四条小腿、四条大腿与机身组成 13 个接触组。绿色轮廓表示世界模型使用的代理几何。青色箭头为模型用上一步状态和当前动作预测的接触力。橙色为 mjlab 求解器同一控制周期的 5 个物理子步平均接触力。实际力箭头锚点按子步接触力模长加权。为区分重叠箭头，绘制时左右偏移 9 mm。箭头默认每牛顿 2 mm，最大 45 cm，低于 0.5 N 隐藏，面板保留实际数值。
- 右侧 Error 为选中部位的三维力差的模长，Mean/13 为全部 13 组的平均误差。Next-state error 依次为机身位置、线速度、角速度的单步向量误差。初始暂停时尚无仿真测量，按 → 后才开始对比。力曲线覆盖最近 100 个控制周期。
- `--diagnostics N` 每隔 N 步打印一次原始数值。包含实际送入策略的观测与扫描、FPM 启用后的世界坐标、各组预测力与仿真力、接触位置、预测载荷概率和机身误差。`--commands N` 按相同间隔输出各关节的目标值。

### 策略实际输入

下表是新版策略归一化前的观测顺序，索引从 0 开始。旧存档本体观测的最后三项仍为速度、侧向位置和航向误差。

| 索引 | 维数 | 物理量或计算 |
| --- | ---: | --- |
| 0–2 | 3 | 机身坐标系线速度 |
| 3–5 | 3 | 机身坐标系角速度乘 0.2 |
| 6–8 | 3 | 重力单位向量投影到机身坐标系 |
| 9–22 | 14 | 所有关节相对零位的 sin(q − q_home)，含后轮 |
| 23–36 | 14 | 关节速度乘 0.05，含后轮 |
| 37–48 | 12 | 上一控制周期的组合动作编码，可能超出 ±1 |
| 49–50 | 2 | 全局步态相位的正弦和余弦 |
| 51–52 | 2 | 当前航点在机身航向坐标系中的相对 XY，向量长度最多 5 m |
| 53–54 | 2 | 目标偏航角减当前偏航角的正弦和余弦 |
| 55 | 1 | 本回合剩余秒数 |

FPM 读取以上 56 维，输出四足各自的二维落点预测。9×9 扫描的 Actor 输入共 396 维，依次为上述 56 维、324 个相对高度、8 维航向坐标系下的扫描中心和 8 维安全目标相对该中心的偏移。相对高度为机身高度减地形高度再减 0.4 m，裁剪到 ±1。Critic 额外读取 50 个大范围高度点、4 个接触标志及前足、前小腿和其他部位的 3 个最小净空，共 453 维。旧 5×5 存档使用 100 个相对高度，配合五维指令时 Actor 为 172 维，Critic 为 229 维。此类存档仅用于回放和评估。

世界模型输入为 312 维，包括 40 维机体和关节状态、122 维原有地形特征、124 维轮端特征、当前与上一步各 12 维组合动作、2 维时钟。轮端特征包含两个后轮共 10 个接触位置的间隙、法向与速度，以及每轮 9×3 的局部高度。模型分别计算 21 个位置的受力，按原来的 13 个接触组汇总。仿真提供实测力、轮轴力矩和分区碰撞标签，用于监督与评测。

## 训练输出

运行产物保存在本地 `runs/`，不随源码发放。每次使用独立输出目录。匹配任务和版本后才恢复权重；详细续训约束见 [Agent 交接](AGENTS.md)。

## 修改后上传和训练（原始模式）

严格任务请使用 [交接与运行说明](START_HERE.md) 中的命令。

先用 `git diff` 和 `git colab pack --include-mjcf` 在本机检查改动和上传文件。只有在允许将简化训练模型传给个人 Colab 时才使用 `--include-mjcf`。这个选项仅附加本地 `assets/t1.xml`，Git 忽略规则保持不变。默认上传当前工作区，包括允许目录下尚未提交的新文件。工作区含敏感信息时先移走它们。项目用 [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) 直接同步，本地 Git 独立管理版本，不需要公开代码或在 notebook 中保存 GitHub 令牌。使用 GitHub 私有仓库时仍然不要上传训练产物或授权文件。

**下列启动命令会消耗账号算力。** 在本机保留终端运行。已有权重时，下面一条命令会申请独立 T4、上传工作区、安装依赖、从本机恢复并追加 32 轮、取回权重与日志、释放 T4。删除 `--resume` 可从头训练。

```bash
./tools/t4.sh --resume --include-mjcf --num-envs 64 --rollout 40 --iters 32 --save-every 8
```

希望固定到某个 Git 版本，或在同一台 T4 上多次修改时，可以改用分步方式。两个流程选一个即可。

```bash
git colab start --gpu T4
git colab push HEAD --include-mjcf
git colab setup
git colab train --num-envs 64 --iters 32 --rollout 40 --save-every 8
git colab pull --metrics
git colab resume --num-envs 64 --iters 8 --rollout 40 --save-every 4
git colab eval --device cuda:0 --seed 101 --steps 300
git colab pull --metrics
git colab stop
colab usage
```

- `git colab push HEAD` 只上传当前提交，使用前先提交希望训练的改动。`git colab push` 直接传工作区。每次推送会验证 SHA-256 并切换源码目录，训练进行中不要推送。新会话和依赖变更后需要 `setup`。
- 训练输出在云端 `/content/t1-runs`，与代码目录分开。每次 `pull --metrics` 校验下载，在本机 `runs/` 中按 SHA-256 保留被替换的旧文件。远端临时盘随会话消失，长训建议分段并经常拉取。
- `resume` 总是上传本机 `runs/latest.pt`，在同一会话追加前也要先拉取。恢复四组网络、优化器和归一化统计，重新初始化仿真。轮数为**追加量**。布局种子、玩具数、步态参数、网络宽度与轮阻尼沿用存档。更改这些参数请从头训练。新会话的指标文件仅含本次训练，旧文件保留在本地。
- 一键脚本在下载连续失败两次时会保留 T4 以便取回结果，仍会计费。中断、断网或异常退出后立即用 `git colab status` 和 `colab sessions` 核实状态。必要时运行 `git colab pull --metrics`，随后 `git colab stop`。脚本没有自动计时上限。
- 会话状态位于本仓库的 `.git/colab`，名称为 `t1-foothold`。上传清单限定在 `assets/`、`t1/`、`qyro_t1/`、`tests/`、`tools/` 及少量顶层文件，排除隐藏文件、常见密钥、虚拟环境、日志和权重。

## 从哪里改实验

| 文件 | 内容 |
| --- | --- |
| [资产说明](assets/README.md) 与 [robot.py](t1/robot.py) | T1-V2 原始型号，12 个腿部动作，两个无驱动后轮，默认被动阻尼 0.5 |
| [gait.py](t1/gait.py) | 默认精准猫步为四拍，频率 0.86 Hz、支撑占比 79.3%、目标速度 0.20 m/s、抬脚 85 mm。也保留对角小跑和旧猫步的时钟 |
| [world_reference.py](t1/world_reference.py)、[leg_ik.py](t1/leg_ik.py) 与 [foothold_safety.py](t1/foothold_safety.py) | 跨步保存落足计划、生成 IK 参考与组合动作、检查落足轮廓和运动学可达性 |
| [course.py](t1/course.py) | 场长 2.6 m，`straight` 宽 1.1 m，`fan` 宽 2.2 m。相同几何产生碰撞体、1.5 cm 高度网格与三维距离查询 |
| [task.py](t1/task.py) 与 [sim.py](t1/sim.py) | 时钟进入观测、参考动作和奖励。腿部策略输出逆运动学参考的残差。物理步长 4 ms，每 5 步控制一次。用求解器接触力提取落足 |
| [ETH 模块对应关系](t1/eth/PROVENANCE.md) 与 [learner.py](t1/learner.py) | 复用 ANYmal 地形查询，适配接触冲量世界模型、四足落点预测、策略、价值网络及事件截断回报。新训练每足查询 9×9 网格，兼容回放 5×5 存档 |

这是可训练的最小移植。训练从当前采样批次学习，世界模型训练窗口为 8 步，CUDA 计时训练每批 4096 条想象轨迹，BPTT 固定 32 步。未复现完整经验回放。固定场地训练使用单个布局，历史入口 `tools.timed_train` 按时间分段切换场地。[首碰终止课程](START_HERE.md#首碰终止课程如何升降级)按起跑线回合的无碰撞到达率升降级，约 65% 的重置从无初始玩具碰撞的场内位置出发。可用 `--start-line-only` 强制从起点出发。玩具不滚动，地形来自仿真真值，轮缘与地形法向接触为近似。权重仅供仿真实验。

## 怎样判断是否进步

训练日志中的 `ik_valid_rate` 按腿和控制步取平均，正常使用名义支撑动作的腿也算有效。它不能直接表示落地成功率。`residual_rms` 记录实际补偿相对参考动作的均方根。

评测从起点出发。以足端纵向位置在 0.30 到 2.90 m 内且由离地转为接触的事件计数。接触按该控制周期平均竖直力大于 2 N 判定。`field_toy_rate` 为落地周期内该足与玩具产生大于 0.5 N 接触的比例。`field_precise_rate` 还要求该足没有上述接触、足底采样最高点不超过 6 mm、有有效目标且距参考落点不超过 5 cm。`cat-smooth` 另报告 1 cm 精度和落地轮廓重叠率。无有效落地时显示 null。训练中从场内起步达到终点不能证明从起点走完全程。

请使用固定的留出种子、起点和两种起步相位，分别报告首碰、前进距离、跌倒和无碰撞到达。相同后端和场地上进行配对评估；本仓库不含历史评估记录。

## 换电脑

安装、环境注册、训练和 Colab 配置见 [START_HERE.md](START_HERE.md)。
