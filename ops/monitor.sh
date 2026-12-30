#!/usr/bin/env bash
set -euo pipefail
umask 077
code="$(cd "$(dirname "$0")/.." && pwd -P)"
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void
exec "${PY:-python3}" -IB "$code/ops/observe.py" "$@"
