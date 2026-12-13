#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -d /content ]] || { echo 'Run this setup on a Colab GPU runtime.' >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if ! command -v uv >/dev/null; then python -m pip install -q uv==0.11.16; fi
export UV_HTTP_TIMEOUT=180 UV_LINK_MODE=copy
ENV=/content/t1-env
if ! test -x "$ENV/bin/python"; then uv venv --python 3.12 "$ENV"; fi
uv pip install --python "$ENV/bin/python" --torch-backend cu128 -r requirements.txt
uv pip install --python "$ENV/bin/python" --no-deps --no-build-isolation -e .
"$ENV/bin/python" - <<'PY'
import importlib.metadata as m
import torch, mjlab, mujoco_warp
from mjlab.tasks.registry import list_tasks
from qyro_t1 import TASK_ID
if TASK_ID not in list_tasks():
    raise SystemExit("QYRO T1 task plugin was not discovered")
if not torch.cuda.is_available():
    raise SystemExit("GPU unavailable. Select a GPU runtime.")
print("Ready:", torch.cuda.get_device_name(), {pkg:m.version(pkg) for pkg in ("mjlab","mujoco","mujoco-warp","warp-lang","torch")})
PY
