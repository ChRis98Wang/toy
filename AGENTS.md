# Toy T1 Agent 交接

## experiment/isaaclab-3.1-tgi

本机和 194 均用 [Isaac Lab 3.1 验收说明](ISAACLAB_31.md)，使用独立虚拟环境，本机手动启动 `--lab-task cat-progressive` 四拍猫步渐进课程，194 手动启动 `--lab-task trot-risk` 对角小跑严格课程。两机同时启用物理步图和 Actor 前反向图。不得沿用旧的 TOY_CUDA_GRAPH=0 或拆分微批设置。检查两个扫描阶段的真实回放次数。未经 GPU 验收不得宣称已提速或已部署。保留公司 GPU 手动启动与私有资产限制。下文原安装和回放命令仅供父分支 mjlab 环境使用。

## 父分支

`experiment/tgi-no-teacher-risk` 只覆盖 toy 原生 TGI 的 T1 小跑避障仿真，使用 mjlab 和 MuJoCo Warp。与 Shoumen 守门分开维护奖励、控制器和权重。公司 GPU 由操作者手动启动。不要自动开 Colab、长训或改真机。

[无教师 Trot + Risk](README.md#无教师-trot--risk) 使用严格课程、`trot-clearance` 和 `--toy-risk expected`。省略此选项会关闭 Risk。不得同时传 `--continue-on-contact`。恢复训练需匹配风险模式与超限阈值。

## 首次运行

Linux x86_64、Python 3.12、uv。另行在公司许可范围内从 SW 当前 Toy 工作区取得已验证的简化 MJCF `assets/t1.xml`，放到本仓库相同相对路径。仓库不发布该文件、厂商 URDF/CAD/STL、权重、实验日志和 access tokens。上游原始 T1-V2 XML 不是直接替代品。本项目需要特定的关节名、接触组及 `home` keyframe。已有原始 STL 仅用于可选本地渲染，不参与物理。

```bash
test -s assets/t1.xml
bash install.sh cpu
./tools/local.sh test
```

GPU 训练前安装 `bash install.sh cu128` 并确认 `nvidia-smi`。新实验先跑小规模，输出使用新目录。训练、评估、回放和导出仅接受本分支的 `learner.action_contract = direct_joint_v1` 存档。无匹配权重时从头训练。

```bash
OUT="runs/toy-pilot-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m tools.strict train --device cuda:0 --toys 16 \
  --limit-n 0.5 --dr-profile pilot --num-envs 64 --rollout 40 --iters 1 --out "$OUT"
```

`tools/contact_course.sh` 默认使用 [`deploy` 随机域](DEPLOY_DR.md) 和 `fan` 航点。可单独设置 `DR_PROFILE=off` 或 `WAYPOINT_MODE=straight` 做对照。迁移初始化时须匹配存档的随机域。直接调用 Python 训练入口时，传入 `--dr-profile deploy --waypoint-mode fan`，并设置 `IMAGINATION_MICROBATCH=4096`，即可复现脚本的随机域、航点与分组设置。

`--dr-profile pilot` 开启小范围几何/动力学随机化，省略则关闭。`holdout` 只能做评估。详见 [DOMAIN_RANDOMIZATION.md](DOMAIN_RANDOMIZATION.md)。需要长时课程时才改用 `tools.strict_timed`，并先人工确定预算。续训会检查源码、runner、原预算和阈值。

```bash
PT="$OUT/latest.pt"
.venv/bin/python -m tools.strict eval --device cpu --toys 16 --limit-n 0.5 \
  --seeds 101 102 103 --steps 900 --checkpoint "$PT" \
  --output "runs/toy-eval-$(date +%Y%m%d-%H%M%S).jsonl"
./play.sh --checkpoint "$PT" --training-scene --toys 16 --limit-n 0.5 --once
```

同版两组权重传给同一个 `--checkpoint A.pt B.pt`，相同种子、两种对角相位、同样步数和碰撞阈值比较。先保住 16 玩具基线，不用默认 112 玩具的可视化来断言性能。回传起始权重文件名、命令、脱敏评估 JSONL、实际随机化清单 `dr_resolved.json`（若启用）。评估看无碰撞到达、行走距离、首碰部位/力、跌倒。仅在显式引导对照中检查 `target_blocked`。未获准的日志/模型不进仓库。

## 不变量 / 从哪里改

- `t1/task.py` 的五维指令包含航向坐标系下当前航点的相对位置、偏航差的正余弦和剩余秒数。仿真与想象都按 20 ms 推进，想象起点应继承采样时的航点、倒计时与落足计划。
- `t1/learner.py` 的 Actor 输入为 56 维含指令的本体观测、324 维局部高程和 8 维 FPM 预测落点。Critic 可额外读取几何安全目标偏移。该偏移不得进入 Actor 或 FPM。训练不提供 Teacher 动作标签或动作 MSE。
- `t1/task.py` 将策略输出的 12 维归一化动作换算到固定 home，在关节与执行器限位内执行。仿真、想象和导出的动作定义必须一致。相位是观测特征，不能叠加相位步态、IK 参考或回退控制器。
- `t1/foothold_safety.py` 和 `t1/leg_ik.py` 用于训练与诊断的几何筛选。正常策略评估不混入对照动作。仅用显式 `--reference`、`--guidance` 做独立对照。用 [TorchScript 导出](README.md#导出策略)检查独立推理，调用方仍须提供状态、指令和地形图。
- `qyro_t1/contacts.py` 和 `qyro_t1/control.py` 每控制步检查 5 个物理子步。严格模式下实际玩具接触超过 0.5 N 即终止。[继续行走课程](CONTACT_COURSE.md)记录碰撞并扣分。目标几何合法不能保证足体轨迹无碰撞。
- 修改奖励前固定 DR、起点、布局和样本预算。短跑只证明入口可运行，通关率需在留出种子上配对评估。
