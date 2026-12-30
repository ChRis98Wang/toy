# V5 Direct 单机同步训练交接

从仓库根目录执行。[一行启动命令和卡数表](README.md) · [模型、控制器及判定窗口](V5_DIRECT.md)

## 安装和资产

建议使用 Linux x86_64、Python 3.12、独立 Isaac Lab **源码发行版 3.1.0** 的无窗口环境。这里的仿真由 `qyro_t1.lab_physics.ToyPhysics` 接入 Lab 的 `SimulationContext`，实际求解器是 MuJoCo Warp。训练不需要启动 Isaac Sim GUI。旧 `install.sh` 和仓库根目录的 `pyproject.toml` 属于另一套 mjlab 任务，安装到单独的环境。

需要事先准备授权的简化 T1 MJCF，具有项目约定的关节、接触分组和 `home` keyframe。公开源码不含该文件。把只读文件挂载在 `assets/t1.xml`，或设置 `T1_XML` 后按下例创建本地链接。可选的显示网格放在 `robot_source/meshes`。训练默认与 V5 Direct 基线一样使用场景网格。只有主动启用机器人自遮挡才传 `--robot-mesh-dir`，之后回放和评估必须使用相同网格。

已有对应 Lab 环境可直接激活。新环境可从带有 `VERSION`、`uv.lock` 的 Isaac Lab 3.1.0 源码目录创建。设置 `LAB_ROOT` 指向这个目录，只在新的独立环境执行安装步骤。

```bash
test "$(cat "$LAB_ROOT/VERSION")" = 3.1.0
(cd "$LAB_ROOT" && uv sync --locked --python 3.12 --extra test)
export PY="$LAB_ROOT/.venv/bin/python"
uv pip install --python "$PY" 'scipy>=1.17' PyYAML tensorboard Pillow
test -s assets/t1.xml || ln -s "${T1_XML:?set T1_XML to an approved absolute path}" assets/t1.xml
test -s assets/t1.xml
```

实际核对的组合为 Torch 2.11.0+cu130、MuJoCo 4.1.0、mujoco-warp 4.1.0、warp-lang 1.20.1。服务器还需相容驱动、NCCL、可用的 `nvidia-smi` 和可写的临时目录及 Warp 编译缓存。源码版 Lab 的独立 Python 包在本次环境中显示 52.2.1，发行版看源码 `VERSION`。MuJoCo 也可由 `mujoco-core` 提供。以下检查用模块实际版本和接口，避免依赖本机的包元数据补丁。

```bash
CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void "$PY" - <<'PY'
import sys, torch, mujoco, mujoco_warp, warp, isaaclab
from isaaclab.physics import PhysicsCfg, PhysicsManager
from isaaclab.sim import SimulationCfg, SimulationContext
from qyro_t1.lab_physics import ToyPhysics
assert sys.version_info[:2] == (3, 12)
assert torch.__version__.split("+")[0] == "2.11.0"
assert mujoco.mj_versionString() == mujoco_warp.__version__ == "4.1.0"
assert warp.__version__ == "1.20.1"
print(isaaclab.__version__, torch.__version__, torch.distributed.is_nccl_available())
PY
```

## 计划和 CPU 验证

计划仅查语法、整除、模型、优化器与协议，不查询物理设备，不创建训练目录。下面的括号把隐藏 GPU 的变量限定在 CPU 验证中。若环境不提供 `taskset`，可用调度器限定两个可用 CPU。每次为训练或评估指定新目录。

```bash
(
  set -eu
  export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void GLOO_SOCKET_IFNAME=lo
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
  export PYTHONPATH="$PWD/student:$PWD${PYTHONPATH:+:$PYTHONPATH}"
  for ids in 0 0,1 0,1,2,3 0,1,2,3,4,5,6,7; do
    bash distill.sh v5-direct --gpus "$ids" --num-envs 1024 --plan
  done
  bash distill.sh v5-direct --device cpu --num-envs 6 --batch-envs 3 --iters 1 --out runs/v5-cpu
  bash distill.sh v5-direct --device cpu --cpu-workers 2 --num-envs 12 --batch-envs 3 --iters 2 --out runs/v5-gloo
  "$PY" -m pytest -q -rs student/forget_me_not/t1/test_{v5_direct,v5_parallel,rl_parallel,rl_gait_reward,foot_rank,nominal_gait,trajectory_bias,trajectory_guard}.py
)
```

`--cpu-workers 2` 使用真实 Gloo，要求允许本机回环 TCP。命令遇到 socket 禁令会失败，绝不自动降级。禁用 socket 的 CI 可在上述 CPU 环境中单独执行 `"$PY" -m pytest -q -rs student/forget_me_not/t1/test_v5_parallel.py`。其中 `file` 和 `file-pins` 两项用 FileStore 交换测试张量，执行真实两进程 Lab 物理、V5 rollout、反向、Adam 和 KL 检查。固定接触夹具人工指定玩具和取样拍。晋降级、非零 β、退火边界使用构造的证据验证，不能用作实训成功率。全仓对照命令是 `"$PY" -m pytest -q -ra --continue-on-collection-errors`，历史 mjlab 测试需在对应独立环境复核。

## 运行契约

- 每个节点只运行一次 [README 的命令](README.md)。`--gpus` 指定物理编号，沿用上游 UUID 查询、可见范围检查、空闲检查和互斥锁。编号须唯一、非负、无前导零。实跑先检查所有卡是否存在、无计算进程且至少 90% 显存空闲。父进程使用 `torch.multiprocessing.spawn`，每个子进程仅看到其 UUID，对 Lab、Warp、Torch 均为 `cuda:0`。使用节点本地文件会合，数据并行用 NCCL。不要从外层再套多进程启动器。
- `world_size` 是卡数。V5 的 `--num-envs` 是全局总数，必须整除，每个进程至少 3 个环境。`--envs-per-gpu` 可替代它。内部及存档 `num_envs` 仍表示单个场景的大小。以 `global_envs`、`envs_per_rank` 和 `global_batch` 查看实际分配。默认 1024 个环境中 614 条 PPO、410 条确定性通道，整图独立打乱，故障隔离后有效数以日志为准。
- 所有多进程任务均从随机参数开始，拒绝旧 student、Teacher、源摘要及 `--resume`。原单进程的同目录续训接口保留兼容性。模型及辅助头按相同种子构造并广播。布局和场景随机种子为 `seed + layout + 1000003 × rank`。每拍原始自视角 ToF 为 288×190 光轴 Z，策略为 72×42，日志张量按高、宽记录。保留完整 deploy DR、Mix I、重 V25、同步记忆库、Transformer、四足 5×2 风险和 1.65 Hz 时钟。
- 全局有效样本和 PPO 优势矩统一归一化。足底、分叉、三类轨迹标签、未来窗口和每足匹配排序按各自全局分母加权。只在同源同腿内配对。梯度归约后裁剪，每轮一次 Adam 提案。回放和历史重建取所有 rank 的最大 KL 决定是否接受、回退和更新学习率。重试超限整组失败。
- 每 25 轮一图。每图跨 rank 合计确定性到达数与完成回合数，至少 256 回合，再按原协议四图等权判定。到达率须 ≥65%，其余条件见 [课程](V5_DIRECT.md)。两窗达标晋级，两窗不达标降级。α 在 #45000 更新后严格为零，#45001–50000 全程纯策略。四足排序证据按全局计数进入 12 图窗口，β 只在布局边界改变。每轮核对课程、α、β 及学习率状态。
- 仅 rank 0 发布根目录 `metrics.jsonl`、`progress.json`、`student.pt` 和 `latest.pt`。两份权重分别通过临时文件原子替换。第 1 轮、每 25 轮和末轮保存。`rank-XX/worker.jsonl` 为分卡日志。任一 worker 失败时启动器报错并回收同组进程。不要把测试权重或日志放进版本控制。
- 全局日志看 `student_only`、`student_all`、`global_ppo_samples`、`global_steps_per_second`、`wall_steps_per_second`、`global_ppo_exact_kl`、`ppo_guard_kl_after`。逐卡看 `gpu_steps_per_second`、`gpu_sync_s`、`gpu_ppo_exact_kl`、`gpu_peak_mib`、`gpu_peak_reserved_mib`、`gpu_free_end_mib`。峰值是 Torch 分配/预留，各卡峰值之和不代表同时占用，Warp 和 NCCL 也会消耗显存。风险看 `v5_*_hit_steps`、`v5_*_pairs`、`v5_*_correct`、`traj_*_count` 和 `fork_valid_sources`。无完成回合的到达率为 null，无玩具时不生成风险监督。其余未聚合的探针以本地诊断为准。

## 单进程回放和评估

```bash
pt=runs/v5-direct-8/student.pt
bash distill.sh play --device cpu --headless --full-dr --start-mode mixed --tof --steps 32 --checkpoint "$pt"
bash distill.sh eval "$pt" --device cpu --no-lab-graph --eval-full-dr --eval-mix-i-dr --start-mode mixed --no-progressive-timeout --finish-lead-m 0.15 --fan-fov-deg 112 --num-envs 2 --toys 0 --layouts 1 --out runs/v5-format-check
```

这两条只检查加载和控制链路。最终独立验收应对两条命令都加 `--require-zero-ik`，使用多个未参与训练的种子、非空玩具密度和完整回合，核对每足实测接触、到达分母、跌倒、出界及超时。风险排序正确率不能替代实测避障。
