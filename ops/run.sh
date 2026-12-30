#!/usr/bin/env bash
# Dot launches a new run only on a physical card already assigned to this task.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
code="$(pwd -P)"
work="$(dirname "$code")"
action="${1:-plan}"
export PY=/home/sw/robotics_envs_20261226/IsaacLab-3.1.0/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=1 MAX_JOBS=1 PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled HF_HUB_OFFLINE=1
export PYTHONPATH="$work/../local/meta" T1_MESHDIR="$code/robot_source/meshes"
unset LD_LIBRARY_PATH VIRTUAL_ENV PYTHONHOME
if [[ "$action" == plan && $# -le 1 ]]; then
    export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void
    exec bash distill.sh v5-direct --gpus 0 --num-envs 1024 --iters 50000 --seed 31517 --plan
fi
if [[ "$action" != new && "$action" != resume || $# -lt 2 || $# -gt 3 ]]; then
    echo 'Usage: bash ops/run.sh plan | new|resume PHYSICAL_GPU [1024|768|512]' >&2
    exit 2
fi
gpu="$2"
envs="${3:-1024}"
if [[ ! "$gpu" =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo 'Dot must explicitly assign one physical GPU.' >&2
    exit 2
fi
case "$envs" in
    1024) name=v5-direct ;;
    768|512) name="v5-direct-$envs" ;;  # Use only after an observed OOM at the preceding size.
    *) echo 'Use 1024, or 768/512 after OOM.' >&2; exit 2 ;;
esac
out="$work/runs/$name"
[[ ! -L "$work/runs" && ! -L "$out" ]] || exit 1
extra=()
if [[ "$action" == new ]]; then
    if [[ -e "$out" ]]; then echo "Run exists: $out" >&2; exit 1; fi
else
    [[ -f "$out/latest.pt" && ! -L "$out/latest.pt" && ! -e "$out/FIXTURE_ONLY.txt" ]] || exit 1
    extra=(--resume)
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
export XDG_CACHE_HOME="$work/.gpu-cache/$name"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export PATH="$(dirname "$PY"):/usr/local/bin:/usr/bin:/bin"
mkdir -p "$work/runs" "$XDG_CACHE_HOME"
exec bash distill.sh v5-direct --gpus "$gpu" --num-envs "$envs" --iters 50000 --seed 31517 \
    --out "$out" "${extra[@]}"
