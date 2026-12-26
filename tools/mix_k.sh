#!/usr/bin/env bash
# Fork the original paused I once. No scheduler, intermediate evaluations or auto-restart.
set -euo pipefail
launch=(--run)
if [[ "${1:-}" == --prepare-only ]]; then
    launch=()
    shift
fi
if (( $# < 2 || $# > 3 )); then
    echo 'Usage: mix_k.sh [--prepare-only] PREVIOUS_RUN NEW_OUTPUT [TARGET_ITERATION]' >&2
    exit 2
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
previous="$(realpath -e -- "$1/I")"
out="$(realpath -m -- "$2")"
through="${3:-6000}"
if [[ ! "$through" =~ ^[1-9][0-9]{3,4}$ ]] || (( through <= 1800 || through > 50000 || through % 25 )); then
    echo 'Target must be a multiple of 25 between 1825 and 50000.' >&2
    exit 2
fi
if [[ "$out/" == "$previous/"* || -e "$out" ]]; then
    echo 'Use a new output directory outside the original I trial.' >&2
    exit 2
fi
py="$(realpath -s -- "$(command -v "${PY:-python3}")")"
cd "$root"
export PYTHONNOUSERSITE=1 PYTHONSAFEPATH=1
export PYTHONPATH="$root/student:$root${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
# Use the recorded checksum, not a freshly computed digest of a possibly newer file.
metadata="$("$py" - "$previous" <<'PY'
import json
from pathlib import Path
import sys

folder = Path(sys.argv[1])
info = json.loads((folder / "manifest.json").read_text())
report = json.loads((folder / "report-1800.json").read_text())
if info["branch"] != "experiment/toy-distill-mix-i" or report["health"]["through"] != 1800:
    raise SystemExit("Expected the original Mix I 1800 report")
print(report["checkpoint"])
print(info["mesh"] or "")
PY
)"
mapfile -t input <<<"$metadata"
geom=()
if [[ -n "${input[1]:-}" ]]; then geom=(--robot-mesh-dir "${input[1]}"); fi
if [[ ! -e assets/t1.xml && -s "$previous/code/assets/t1.xml" ]]; then
    mkdir -p assets
    ln -s "$(realpath -e -- "$previous/code/assets/t1.xml")" assets/t1.xml
fi
test -s assets/t1.xml || { echo 'Missing the original private assets/t1.xml' >&2; exit 1; }
exec "$py" -m tools.fork_risk_map "$previous/train/latest.pt" --spatial-actor \
    --out "$out" --source-sha256 "${input[0]}" --extra-iters "$((through - 1800))" \
    "${geom[@]}" "${launch[@]}"
