#!/usr/bin/env bash
set -euo pipefail
umask 077
code="$(cd "$(dirname "$0")/.." && pwd -P)"
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void
exec /home/sw/robotics_envs_20261226/IsaacLab-3.1.0/.venv/bin/python -IB "$code/ops/observe.py" "$@"
