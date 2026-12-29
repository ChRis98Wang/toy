# K-Trajectory-Risk · V3

从 `72c46c1` 单独分叉。先用冻结的 Trot Precision 第 24,361 轮教师，从零蒸馏新学生。V2 存档仍用 V2 的网络。V3 新增的轨迹头只有 1,955 个可训练参数，所有腿和所有候选共享。控制端保留一条 12 维关节输出路径。仿真、教师、排序损失、Critic 均不进部署包。

## 四卡同步蒸馏一个 V3 学生

用原 Toy 训练环境。保留私有简化 `assets/t1.xml`。将 TEACHER 设为原 96 玩具教师的绝对路径，GPUS 设为四张空闲物理卡号。有私有网格的训练沿用原 MESH 路径。--plan 只做 CPU 预检，--run 检查空闲卡并启动后台任务。脚本拒绝覆盖旧目录或占用已有训练的卡。

```bash
export GPUS=0,1,2,3  # 按实际空卡填写
export OUT="$PWD/runs/k-trajectory-$(date +%Y%m%d-%H%M%S)"
bash tools/train_k_trajectory.sh --plan
bash tools/train_k_trajectory.sh --run
```

```bash
tail -n 10 "$OUT/full/train.log"
python3 tools/k_training_check.py "$OUT" --last 100
```

每卡默认 1,024 环境，四卡共 4,096 环境，每轮 128 步，50,000 轮，种子 31517。保留起点前方方阵、deploy、ToF V25 和 K-Motion 课程。新脚本默认 `compact`，6 层 × 4 头，宽 128，FFN 512。命令前设 `PROFILE=paper` 可对齐原 6 层 × 8 头、宽 256、FFN 1024 的对照规格。两者保留 40 个近期槽和 160 个长期槽，独立的 8 帧落足安全图记忆，以及相同的传感器接口。比较 V2 与 V3 的轨迹监督时请固定容量和梯度配置。旧的启动命令不变。

只启动一个协调进程，四张卡各自运行一个物理仿真进程。每轮 524,288 步。四卡采用相同玩具数和随机域档位，布局种子相隔 1,000,003。有效样本加权合并梯度，PPO 优势跨卡标准化，按各卡最大 KL 回退。主进程写入唯一存档和全局回合指标，风险诊断按卡保留。检查 world_size、global_envs、global_steps_per_second、max_sync_fraction、gpu_peak_mib 和 layout_seeds。卡忙或型号环境不支持 NCCL 时不自动改成独立训练。单卡仍可设 GPU 并取消 GPUS。

## 另一组四卡单独做 Action-Risk Full 三头微调

保留现有三头任务。等另外四张卡空闲后再启动。使用已固定的 Action-Risk-Full 蒸馏 latest.pt 完整副本。禁止用只有推理权重的 student.pt、旧 RL 权重或 V3 代替。脚本检查模型类型、文件摘要和动作风险头，复用 B 组入口。--run 为前台任务，请用训练机的持久会话。以下卡号仅为例子。

```bash
export GPUS=4,5,6,7
export OUT="$PWD/runs/action-risk-three-$(date +%Y%m%d-%H%M%S)"
export SRC=/path/to/pinned/action-risk-full/latest.pt
bash tools/train_action_risk_three.sh --plan
bash tools/train_action_risk_three.sh --run
```

每卡 640 环境，128 步，5,000 轮。全物理和强视觉随机，教师退出。共享特权 Critic 的导航、跌倒、玩具三项分别估计价值，按 1、1、1.25 合成优势后全局标准化一次。可用 NAV_WEIGHT、FALL_WEIGHT、TOY_WEIGHT 匹配原实验。保持真实碰玩具代价和预警监督，未自动放开未经验证的风险梯度引导。Actor 结构继承存档，此路线仍需单独评估模型体积。

## 怎样学习安全轨迹

- ToF + 里程估计提供静态足底安全图，以 2 cm 分辨率存入独立记忆。对齐查询中心与前后左右各 4.5 cm 的五个位置。每个点展开普通摆腿和额外 3 cm 峰高两条轨迹。逐腿共享的 30 维状态和 12 维候选特征进入同一个解码器。每条轨迹分别预测首次承重踩玩具、200 ms 内整腿碰玩具、同腿玩具峰力超过 60 N。整腿包括轮胎和轴壳。地面只用于识别承重时刻。
- 每轮最多 64 个确定性学生起点，每个起点选一条早摆期离地腿。每组运行 2 条复现控制和 10 条干预，保持相同初始状态、指令延迟和外力。先核对两条控制与主轨迹。不可达候选无效。未落地、提前截断或数值异常不能产生安全负例，只保留有效前缀内已发生的正例。严格大于 0.5 N 才算接触，严格大于 60 N 才算重碰。
- 训练损失为三个事件分别归一的 BCE 加 0.2 倍排序损失，取三项均值后乘 0.01。排序只在同一起点同腿完整的撞与未撞轨迹之间计算，取 `relu(0.5 + z_safe - z_hit)`。训练时使用原始 logits。概率输入控制器前截断，预测器不能修改共享运动表征。
- 逐腿 Transformer 以 4 头注意力读取 10 个 16 维候选。静态安全图跨帧保存，轨迹风险用当前运动状态重算。读头和门控动作头可被模仿、PPO 及获准的偏好梯度训练。Actor 直接输出 12 个关节目标，运行时不选点做 IK。这里建模的是指定 XY 与弧线下的风险，不外推任意 12 维动作的反事实。
- 蒸馏阶段按教师、确定性学生、PPO 探索分通道，依次为 80/20/0、30/50/20、10/50/40、0/40/60。每 25 轮换布局，12 布局结算，观察确定性学生到达、跌倒、越界及故障，最早第 600 轮末退出预热。课程通过不代表轻碰达标或轨迹预测通过验证。

## 何时启用轨迹偏好

先冻结一份同源快照。在新的输出目录运行独立验证，沿用原训练环境。有 MESH 时各条微调命令均带同一参数。

```bash
PAIR="$OUT/paired-$(date +%Y%m%d-%H%M%S)"
mkdir "$PAIR"
cp "$OUT/full/train/latest.pt" "$PAIR/source.pt"
base=(bash distill.sh rl-finetune "$PAIR/source.pt" --gpus "${GPUS:?}" --trajectory-toys 48)
if [[ -n "${MESH:-}" ]]; then base+=(--robot-mesh-dir "$MESH"); fi
"${base[@]}" --trajectory-mode verify --out "$PAIR/verify"
cat "$PAIR/verify/trajectory-validation-0.json"
```

`verify` 只写报告，不更新模型。验证使用至少 8 张与训练分开的布局，每张 8 个 rollout，物理和视觉全部强随机。只统计曝光时有历史证据、早摆期和完整的物理轨迹。逐头和组合排序、同点抬高更安全及普通更安全两种方向各至少 64 对且一致率至少 55%。各头 Brier 要优于同状态内各候选预测均值，至少 75% 布局组合排序优于随机。以上是实验门槛，不是减碰保证。失败时看 `failed` 与样本数，不给 Actor 加偏好。

通过后，两个独立目录可顺序运行或指定等量不同空闲 GPU 并行运行。多卡微调传 `--gpus 0,1,2,3` 一类的物理卡列表，环境数按每卡计算。不要与现有任务争卡。

```bash
"${base[@]}" --trajectory-mode control --out "$PAIR/control"
"${base[@]}" --trajectory-mode guided  --out "$PAIR/guided"
```

两组重新运行验证，冻结空间图和轨迹头，独立的时间预警头仍可训练。`guided` 未通过会在第一次参数更新前退出。两组都保留真实玩具相关 PPO 代价。只有在验证过的密度上，且安全候选与碰撞候选物理结果相反，组合分差至少 0.02、该腿首步指令有差别、其他腿峰力没有升高时，才训练对安全首步的偏好。比较权重为 1、1、2。没有对离散索引或仿真反传。其余档位不加偏好。默认 `learn` 只继续拟合预测器和普通 PPO。用未参与上述验证的相同布局、相同随机域做闭环比较，报告每米玩具碰撞、峰力、到达、轻碰、跌倒、越界与前进速度。

## 纯学生 ONNX

```bash
bash distill.sh export-onnx "$OUT/full/train/student.pt" --out "$OUT/onnx" --ticks 1050
```

RL 后也可传该组的 `latest.pt`，每次选新目录。V3 的 fresh.onnx 与 hold.onnx 共用同目录 weights.bin。保留 manifest.json 与随包 runner 及深度预处理文件。逐字节去重，权重、计算和状态保持 FP32。需要独立内嵌的两张图可加 `--inline`。请比较整包字节数。导出必须通过两次重置的状态与动作回放校验。未验证板端性能或实机安全。


compact 对整个导出目录执行 15,000,000 字节上限。共享文件必须与两张图一起移动。体积约束不保证 20 ms 时限。RK3576 离线转换使用独立 RKNN-Toolkit2 环境，运行 `python tools/export_rk3576.py "$OUT/onnx" --out "$OUT/rk3576"`。Toolkit2 2.3.2 尚未完成两张整图的编译。可选 --blocks 仅用于独立测试视觉编码器和动作头，缺失记忆、Transformer、风险和关节解码，不能用于接管。
