#!/usr/bin/env bash
# Linux x86_64. Only update the project-specific environment.
set -euo pipefail
cd "$(dirname "$0")"
envdir="${T1_ENV:-$PWD/.venv}"
backend="${1:-cpu}"
case "$backend" in
  cpu|cu128) ;;
  *) echo "Usage: bash install.sh [cpu|cu128]" >&2; exit 2 ;;
esac
command -v uv >/dev/null || { echo 'Install uv first (https://docs.astral.sh/uv/).' >&2; exit 1; }
if ! test -x "$envdir/bin/python"; then uv venv --python 3.12 "$envdir"; fi
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-180}"
python="$envdir/bin/python"
deps=requirements.txt
if [[ "$backend" == cpu ]]; then
  deps=$(mktemp --suffix=.txt)
  trap 'rm -f "$deps"' EXIT
  sed -E '/^(nvidia-|triton==)/d; s/\+cu128$/+cpu/' requirements.txt > "$deps"
fi
uv pip install --python "$python" --torch-backend "$backend" -r "$deps" pytest
uv pip install --python "$python" --no-deps --no-build-isolation -e .
MJLAB_WARP_QUIET=1 "$python" - <<'PY'
from mjlab.tasks.registry import list_tasks
from qyro_t1 import TASK_ID
if TASK_ID not in list_tasks():
    raise SystemExit("T1 plugin not discovered")
print("Registered", TASK_ID)
PY
