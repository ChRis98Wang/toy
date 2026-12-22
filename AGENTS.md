# Toy T1 Agent 交接

**Isaac Lab 3.1 精准落足教师** 支持 `cat-waypoint-c-dr` 和 `trot-waypoint-c-dr`。参见[训练和迁移](LAB_CAT_C_DR.md)、[教师评估](EVAL_TEACHER.md)和 [Lab Play](LAB_PLAY.md)。使用独立 Lab 环境和私有模型，训练由操作者手动启动。原 Lab 预设见[对照与梯度验证](ISAACLAB_31.md)，下方 mjlab 命令仅适用于旧后端。

## 原有 mjlab 工作流

**范围：** T1 四足/后轮玩具避障。mjlab/MuJoCo Warp；和 Shoumen 守门不共用奖励、控制器或权重。只做仿真。公司 GPU 由操作者手动启动；不要自动开 Colab、长训或改真机。

## 首次运行

Linux x86_64、Python 3.12、uv。另行在公司许可范围内从 SW 当前 Toy 工作区取得已验证的简化 MJCF `assets/t1.xml`，放到本仓库相同相对路径。仓库不发布该文件、厂商 URDF/CAD/STL、权重、实验日志和 access tokens。上游原始 T1-V2 XML 不是直接替代品；本项目需要特定的关节名、接触组及 `home` keyframe。已有原始 STL 仅用于可选本地渲染，不参与物理。

```bash
test -s assets/t1.xml
bash install.sh cpu
./tools/local.sh test
```

GPU 训练前安装 `bash install.sh cu128` 并确认 `nvidia-smi`。新实验先跑小规模，输出使用新目录。续训和迁移初始化只接受 `learner.action_contract = world_ik_v1`、56 维本体与指令的匹配存档。旧 54 维版本仅可评估。

```bash
OUT="runs/toy-pilot-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m tools.strict train --device cuda:0 --toys 16 \
  --limit-n 0.5 --dr-profile pilot --num-envs 64 --rollout 40 --iters 1 --out "$OUT"
```

`tools/contact_course.sh` 默认使用 [`deploy` 随机域](DEPLOY_DR.md) 和 `fan` 航点。可单独设置 `DR_PROFILE=off` 或 `WAYPOINT_MODE=straight` 做对照。迁移初始化时须匹配存档的随机域。直接调用 Python 训练入口时，传入 `--dr-profile deploy --waypoint-mode fan`，并设置 `IMAGINATION_MICROBATCH=4096`，即可复现脚本的随机域、航点与分组设置。

`--dr-profile pilot` 开启小范围几何/动力学随机化，省略则关闭；`holdout` 只能做评估。详见 [DOMAIN_RANDOMIZATION.md](DOMAIN_RANDOMIZATION.md)。需要长时课程时才改用 `tools.strict_timed`，并先人工确定预算。新旧计时课程按源码/runner、既有预算和阈值做兼容检查；旧 #1269 只在原 strict 版本续训，可在本版本评估。

```bash
PT=/approved/path/iter-0001269.pt
.venv/bin/python -m tools.strict eval --device cpu --toys 16 --limit-n 0.5 \
  --seeds 101 102 103 --steps 900 --checkpoint "$PT" \
  --output "runs/toy-eval-$(date +%Y%m%d-%H%M%S).jsonl"
./play.sh --checkpoint "$PT" --training-scene --toys 16 --limit-n 0.5 --once
```

两版权重传给同一个 `--checkpoint A.pt B.pt`，相同种子、两种对角相位、同样步数和碰撞阈值比较。先保住 16 玩具基线，不用默认 112 玩具的可视化来断言性能。回传起始权重文件名、命令、脱敏评估 JSONL、实际随机化清单 `dr_resolved.json`（若启用）。评估看无碰撞到达、行走距离、首碰部位/力、跌倒、`target_blocked`，训练奖励不是通关率。未获准的日志/模型不进仓库。

## 不变量 / 从哪里改

- `t1/task.py` 的五维指令包含航向坐标系下当前航点的相对位置、偏航差的正余弦和剩余秒数。仿真与想象都按 20 ms 推进，想象起点应继承采样时的航点、倒计时与落足计划。
- `t1/foothold_safety.py` 和 `t1/leg_ik.py` 排除与玩具重叠、余量不足或不可达的候选。FPM 提供扫描中心。`t1/world_reference.py` 在世界系锁定落点，每步求解 IK。某腿无解时使用该腿的名义步态加策略补偿。显式 Guidance 无解时保持一控制步并以 `target_blocked` 结束。
- `qyro_t1/contacts.py` 和 `qyro_t1/control.py` 每控制步检查 5 个物理子步。严格模式下实际玩具接触超过 0.5 N 即终止。目标合法不能保证足体轨迹无碰撞。
- `t1/learner.py`、`t1/task.py` 和 `tools/strict_timed.py` 使用 IK 参考加 12 维策略补偿。仅补偿量限制在 ±1，上一动作和 WM 读取组合动作。训练不再监督 Teacher 动作。改奖励前固定 DR、起点、布局和样本预算，按同一协议比较。
- 旧版已有 SW CPU 验收 31 项，含几何边界、无候选回退和碰撞；短跑只证明入口可运行，不证明成功率提高。
