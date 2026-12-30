#!/usr/bin/env bash
set -euo pipefail
umask 077
code="$(cd "$(dirname "$0")/.." && pwd -P)"
work="$(dirname "$code")"
cd "$code"
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE=disabled HF_HUB_OFFLINE=1
export T1_MESHDIR="$code/robot_source/meshes"
export PYTHONPATH="$code/student:$code:$work/../local/meta:$work/../local/video"
export XDG_CACHE_HOME="$work/evidence/play/.cache"
export HOME="$XDG_CACHE_HOME" WARP_CACHE_PATH="$XDG_CACHE_HOME/warp"
unset DISPLAY WAYLAND_DISPLAY MUJOCO_EGL_DEVICE_ID PYTHONHOME VIRTUAL_ENV PYTHONSAFEPATH LD_LIBRARY_PATH
ulimit -c 0
mkdir -p "$XDG_CACHE_HOME"
exec /home/sw/robotics_envs_20261226/IsaacLab-3.1.0/.venv/bin/python -B "$code/ops/replay.py" "$@"
