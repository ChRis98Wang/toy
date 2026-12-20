# 本机和 194 · Isaac Lab 3.1 验收

本分支基于无教师 Trot Risk 的 da1b67e。只迁移 tools.strict_timed 训练采样。Isaac Lab SimulationContext 通过自定义 PhysicsManager 运行 MuJoCo Warp 4.1，复用 Toy MJCF、接触 ID、被动轮和逐环境随机域。物理步长 4 ms，每次动作 5 步，控制 50 Hz。TGI、轮端 WM、FPM、奖励、WM 8 步和 BPTT 32 步沿用父分支。没有接入 Steel 或实验性 MDP 编译。已接入 Cat 四拍时钟、几何落点和 TorchScript 导出。Lab 回放入口尚未迁移。

## 每台主机的任务

| 机器 | --lab-task | 步态目标 | 碰撞处理 | 优先看 |
|---|---|---|---|---|
| 本机 | cat-progressive | 四拍 Cat，0.86 Hz，支撑占比 79.3% | 继续前进，按接触事件和力扣分，渐进课程 | 后轮宽度 P95、四足摆动卸载率、轻碰到达率、平均峰值力 |
| 194 | trot-risk | 对角 Trot，1.65 Hz，支撑占比 60% | 首次超过 0.5 N 终止，Risk 预测用于想象回报 | 严格成功率、首碰距离、风险预测 Brier 分数 |

两个预设均使用 Isaac Lab、无教师 TGI、9×9 足端高程、0.20 m/s、扇形航点、deploy 随机域和 16 个玩具起步。两机都用物理步与 Actor 想象前反向 CUDA Graph。WM、FPM 的监督更新和优化器步骤仍独立执行。

Cat 的摆腿顺序为左后、左前、右后、右前。接触课程启用后轮外张约束。时钟用于计算奖励，关节目标由策略直接输出。共用的 trot-clearance 是奖励配置名，实际步态看 gait 字段。Cat 的轻碰到达允许最多两次接触且峰值不超过 60 N。Trot 的严格成功要求无超限接触。两组步态和课程同时改变，不能把到达率差异归因于单一因素。

## 两台主机各自安装

保留原目录与环境，在各自主机原仓库执行。使用当地已批准的私有模型，禁止提交资产。仅使用已分配的空闲 GPU。以下命令不会更换驱动。Linux 4090 先确认 R580 完整版本，CUDA 13.0 GA 对应 580.65.06 起。Warp 1.20.1 包显示 13.4 属正常情况，[官方包说明](https://pypi.org/project/warp-lang/1.20.1/)支持 R580。若 GPU 测试失败请保留首个错误，暂不切换长训。

```bash
nvidia-smi --query-gpu=index,name,driver_version --format=csv
git fetch origin experiment/isaaclab-3.1-tgi
git worktree add --detach ../toy-lab31 FETCH_HEAD
cd ../toy-lab31
uv venv --python 3.12 .venv-lab31
source .venv-lab31/bin/activate
uv pip install --torch-backend cu130 -r requirements-lab31.txt
uv pip check
export CUDA_VISIBLE_DEVICES="${GPU_ID:?请先设置分配的 GPU_ID}"
export WARP_CACHE_PATH="$HOME/.cache/warp-toy-lab31"
mkdir -p "$WARP_CACHE_PATH"
python -c 'import torch,warp as wp; wp.init(); assert torch.cuda.is_available() and wp.is_cuda_available(); print(torch.cuda.get_device_name(0),torch.version.cuda)'
python -m pytest -q -rs tests/test_lab_physics.py tests/test_lab_graph_mode.py
```

要求 CPU 双面接触和 CUDA 两项都通过，跳过 GPU 不算通过。GPU 用同一张卡对比普通物理步和图回放。不要在此虚拟环境运行原 install.sh 或安装旧版 mjlab。将本机原有的私有 assets/t1.xml 链接到新目录同一位置，确认含 home 姿态。

## 两机分别短测

确认已链接私有模型。先选择当前主机的任务，短测与正式训练沿用同一选择。

- 本机执行 `task=cat-progressive`
- 194 执行 `task=trot-risk`

在两台主机各自的新虚拟环境中手动运行，保留首次 Warp 编译时间。以下命令缩短训练预热，保留 32 步反传和 40 步采样。

```bash
out="runs/lab-${task:?请先选择当前机器的任务}-check-$(date +%s)"
test -s assets/t1.xml && TOY_CUDA_GRAPH=1 WM_BATCH=64 IMAGINATION_BATCH=128 IMAGINATION_MICROBATCH=128 \
python -m tools.strict_timed --lab-task "$task" --lab-graph --device cuda:0 --num-envs 64 --rollout 40 \
  --seconds 1800 --max-iters 12 \
  --wm-only-iters 1 --fpm-bootstrap 6 --out "$out"
```

按每轮真实回放次数验收，不能只检查开关。新场景前 5 个物理子步用于预热，随后每控制步回放 5 次。physics_graph_replays 在重建场景时清零。Actor 每次重建先进行 3 次正常更新再开始回放。短测场景不变时，第 5 轮和第 10 轮分别开始固定扫描和 FPM 扫描的回放。

```bash
python - "$out/metrics.jsonl" "$task" <<'PY'
import json, math, sys
from pathlib import Path
rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
assert [r["iteration"] for r in rows] == list(range(1, 13))
cat = sys.argv[2] == "cat-progressive"
for r in rows:
    assert r["lab_task"] == sys.argv[2] and r["gait"] == ("cat-smooth" if cat else "trot")
    assert r["toy_risk"] == ("off" if cat else "expected")
    assert r["stage"].startswith("continue-" if cat else "strict-")
    assert r["backend"] == "isaaclab" and r["lab_graph_requested"]
    assert r["physics_replays_this_iter"] >= 195
assert rows[0]["training_phase"] == "model_warmup"
for phase in ("fixed_scan", "learned_scan"):
    hits = [r for r in rows if r["training_phase"] == phase and r["actor_replays_this_iter"] > 0]
    assert len(hits) >= 2, phase
    assert all(r["actor_graph"] == "replay" and math.isfinite(r["policy_grad"]) and r["policy_grad"] > 0 for r in hits)
    print(phase, [r["iteration"] for r in hits])
assert rows[-1]["graph_captures"] >= 2
PY
```

## 正式切换

使用新输出目录从零开始，移除短测的 --wm-only-iters、--fpm-bootstrap 和 --max-iters，恢复 300 轮预热，第 1501 轮 FPM 接管。恢复默认 2048 环境、WM batch 1024、想象 batch 和微批均为 4096。确认私有 T1 模型上没有反复出现 linesearch iterations limit reached、接触溢出或非有限梯度。保持各自主机的任务参数，用批准的秒数设置 BUDGET_SECONDS，再手动运行。

```bash
TOY_CUDA_GRAPH=1 WM_BATCH=1024 IMAGINATION_BATCH=4096 IMAGINATION_MICROBATCH=4096 \
python -m tools.strict_timed --lab-task "${task:?请先选择任务}" --lab-graph \
  --device cuda:0 --num-envs 2048 --rollout 40 --seconds "${BUDGET_SECONDS:?请设置训练秒数}" \
  --out "runs/lab-${task}-$(date +%s)"
```

续训保留原 --lab-task，不能跨步态或仿真后端 resume。

默认 Lab CUDA 模式下，旧环境变量 TOY_CUDA_GRAPH=0、较小的微批、捕获失败和显存不足都会报错，防止训练悄悄切换到普通执行。显存不足时请在新进程中将 IMAGINATION_BATCH 和 IMAGINATION_MICROBATCH 同步下调。仅排错时可用 --no-lab-graph 关闭物理图并取消 Actor 强制检查，Actor 开关仍由 TOY_CUDA_GRAPH 控制。不要把排错配置用于两台机器的正式训练。

在同一台卡上固定种子、场景、环境数、batch 和课程，对照原 mjlab 和 Lab 同阶段稳定 100 轮的 steps_per_s 中位数、采样与学习耗时。同步核对落足误差、轮力、干净到达率及求解器警告。4004 保持原配置。
