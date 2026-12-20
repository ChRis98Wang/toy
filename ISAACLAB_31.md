# 本机和 194 · Isaac Lab 3.1 验收

本分支基于无教师 Trot Risk 的 da1b67e。只迁移 tools.strict_timed 训练采样。Isaac Lab SimulationContext 通过自定义 PhysicsManager 运行 MuJoCo Warp 4.1，复用 Toy MJCF、接触 ID、被动轮和逐环境随机域。物理步长 4 ms，每次动作 5 步，控制 50 Hz。TGI、轮端 WM、FPM、奖励、WM 8 步和 BPTT 32 步沿用父分支。没有接入 Steel 或实验性 MDP 编译。Cat、回放和其他入口未迁移。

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
python -m pytest -q -rs tests/test_lab_physics.py
```

要求 CPU 双面接触和 CUDA 两项都通过，跳过 GPU 不算通过。GPU 用同一张卡对比普通物理步和图回放。不要在此虚拟环境运行原 install.sh 或安装旧版 mjlab。将本机原有的私有 assets/t1.xml 链接到新目录同一位置，确认含 home 姿态。

## 小规模手动验证

本机与 194 各自先做以下短测。每次使用新目录。首次 Warp 编译可能耗时较长。

```bash
test -s assets/t1.xml && TOY_COMPILE=0 TOY_CUDA_GRAPH=0 WM_BATCH=64 IMAGINATION_BATCH=128 IMAGINATION_MICROBATCH=128 \
python -m tools.strict_timed --backend isaaclab --device cuda:0 --num-envs 64 --rollout 40 \
  --dr-profile deploy --waypoint-mode fan --toy-risk expected --seconds 1800 --max-iters 8 \
  --wm-only-iters 1 --fpm-bootstrap 2 --out "runs/lab-check-$(date +%s)"
```

检查 metrics.jsonl 中 model_warmup、fixed_scan、learned_scan 依次出现，策略梯度有限且非零。再给相同命令添加 --lab-graph 重测，检查 physics_graph_replays 持续增加。该开关只捕获物理步。graph_replays 属于独立 Actor 图。若图捕获失败请退出整个进程，用新进程关闭对应开关再测。

## 正式切换条件

短测存档只用于调试。正式训练从零开始，删去 --wm-only-iters、--fpm-bootstrap 和 --max-iters，恢复默认 300 轮预热与第 1501 轮 FPM 接管。去掉短测环境变量后单独验证 Actor 图在这两个阶段切换时正常。按批准预算设置 --seconds。请勿跨后端 resume。

先在每台卡上分别同规模对照原 mjlab 和 Lab，再比较 Lab 开关物理图。固定种子、场景、环境数、batch 和课程，比较同阶段稳定 100 轮的 steps/elapsed_s 中位数及采样、学习耗时。同步核对落足误差、轮力、干净到达率及求解器警告。没有真机型 GPU 对照前不假设提速。如需回退直接切回原目录与原虚拟环境。4004 保持原样。
