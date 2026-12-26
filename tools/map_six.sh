#!/usr/bin/env bash
# Use the active Lab 3.1 interpreter. Never modify the old experiment or its code.
set -euo pipefail
suite=()
if [[ "${1:-}" == --fade ]]; then
    suite=(--suite fade)
    shift
fi
if [[ "${1:-}" == --continuous ]]; then
    suite+=(--continuous)
    shift
    : "${3:?continuous mode needs an explicit target iteration}"
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
previous="$(realpath -e -- "${1:?expected previous E/I experiment directory}")"
out="$(realpath -m -- "${2:?expected separate output directory}")"
through="${3:-2400}"
if (( $# >= 3 )); then shift 3; else shift 2; fi
py="$(command -v "${PY:-python3}")"
py="$(realpath -s -- "$py")"
cd "$root"
export PYTHONNOUSERSITE=1 PYTHONSAFEPATH=1
export PYTHONPATH="$root/student:$root${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
if [[ ! -e assets/t1.xml ]]; then
    for group in I E; do
        asset="$previous/$group/code/assets/t1.xml"
        if [[ -f "$asset" ]]; then
            mkdir -p assets
            ln -s "$(realpath -e -- "$asset")" assets/t1.xml
            break
        fi
    done
fi
test -s assets/t1.xml || { echo 'Missing the original private assets/t1.xml' >&2; exit 1; }
args=(--previous "$previous" --out "$out" --policy fixed-budget --through "$through")
if (( $# )); then args+=(--gpus "$@"); fi
exec "$py" -m tools.map_six run "${suite[@]}" "${args[@]}"
