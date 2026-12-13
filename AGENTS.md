# Toy T1 Agent 交接

**范围：** T1 四足/后轮玩具避障。mjlab/MuJoCo Warp；和 Shoumen 守门不共用奖励、控制器或权重。只做仿真。公司 GPU 由操作者手动启动；不要自动开 Colab、长训或改真机。

## 首次运行

Linux x86_64、Python 3.12、uv。另行在公司许可范围内从 SW 当前 Toy 工作区取得已验证的简化 MJCF `assets/t1.xml`，放到本仓库相同相对路径。仓库不发布该文件、厂商 URDF/CAD/STL、权重、实验日志和 access tokens。上游原始 T1-V2 XML 不是直接替代品；本项目需要特定的关节名、接触组及 `home` keyframe。已有原始 STL 仅用于可选本地渲染，不参与物理。

```bash
test -s assets/t1.xml
bash install.sh cpu
./tools/local.sh test
```

GPU 训练前安装 `bash install.sh cu128` 并确认 `nvidia-smi`。新实验先跑小规模，输出使用新目录。

```bash
OUT="runs/toy-pilot-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m tools.strict train --device cuda:0 --toys 16 \
  --limit-n 0.5 --dr-profile pilot --num-envs 64 --rollout 40 --iters 1 --out "$OUT"
```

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

- `t1/task.py` 和 `qyro_t1/guidance.py`：显式落足目标按实际箱/柱/球 XY 占地硬筛，边界非法，紧邻外部合法。无解时不发新目标，实际 Guidance 短暂保持并单独终止为 `target_blocked`；老师监督屏蔽无解样本。FPM 的扫描中心不是下达的目标。
- `qyro_t1/contacts.py` 和 `qyro_t1/control.py`：每控制步 5 个物理子步，实际玩具接触 >0.5 N 终止，独立于落足目标几何规则。不要把“目标合法”等同于“足体轨迹不碰”。
- `t1/learner.py`、`t1/task.py`、`tools/strict_timed.py`：世界模型/策略、奖励与老师监督。改奖励先固定 DR、起点、布局和样本预算，并跑同协议 A/B。
- 已有 SW CPU 验收 31 项，含几何边界、无候选回退和碰撞；短跑只证明入口可运行，不证明成功率提高。
