#!/usr/bin/env bash
# Run a CPU evaluation with the local mjlab Python. GPU training belongs in Colab.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MJLAB_WARP_QUIET=1
if [[ -d robot_source/meshes ]]; then
  export T1_MESHDIR="${T1_MESHDIR:-$PWD/robot_source/meshes}"
fi
export PYTHONPATH="$PWD"
PYTHON="${T1_PYTHON:-$PWD/.venv/bin/python}"
if [[ ! -x "$PYTHON" && -z "${T1_PYTHON:-}" && -x ../mjlab/.venv/bin/python ]]; then
  PYTHON=../mjlab/.venv/bin/python
  export PYTHONPATH="$PWD/.cache/colab-wheels:$PWD"
fi
if [[ ! -x "$PYTHON" ]]; then
  echo "Run bash install.sh cpu first, or set T1_PYTHON." >&2
  exit 1
fi
case "${1:-play}" in
  sim) shift; exec "$PYTHON" -m tools.sim_play "$@" ;;
  play)
    shift || true
    for arg in "$@"; do
      if [[ $arg == --viewer ]]; then
        export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
        exec "$PYTHON" -m tools.sim_play "$@"
      fi
    done
    exec "$PYTHON" -m t1.play --device cpu "$@" ;;
  compare) shift; exec "$PYTHON" tools/compare.py "$@" ;;
  test) shift; exec "$PYTHON" -m pytest -q tests "$@" ;;
  preview) shift; export LIBGL_ALWAYS_SOFTWARE=1; exec "$PYTHON" tools/preview.py "$@" ;;
  *) echo "Usage: $0 {sim|play|preview|test|compare} [args]" >&2; exit 2 ;;
esac
