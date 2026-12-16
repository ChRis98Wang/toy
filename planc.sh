#!/usr/bin/env bash
# Run from the existing toy checkout. No downloads, branch changes or background jobs.
set -euo pipefail
cd "$(dirname "$0")"
usage() {
  cat <<'HELP'
bash planc.sh smoke                 # one update on 16 toys, fixed layout 101
bash planc.sh train                 # strict curriculum, 16 toys initially
bash planc.sh train --continue-on-contact
bash planc.sh eval --checkpoint runs/example/latest.pt --toys 0 16
bash planc.sh test                  # CPU unit tests, includes a guided update
bash planc.sh trace                 # draw the seed 101 target regression
PLANC_VARIANT=A|A1|B (default B), DEVICE=cuda:0, T1_ENV=.venv,
OUT=<new directory>, SECONDS_LIMIT=3600, NUM_ENVS=64. Extra flags go to Python.
HELP
}
mode="${1:-help}"
case "$mode" in
  help|-h|--help) usage; exit 0 ;;
  train|smoke|eval|test|trace) shift ;;
  *) usage >&2; exit 2 ;;
esac
python="${T1_ENV:-$PWD/.venv}/bin/python"
[[ -x "$python" ]] || { echo "Missing $python. Install with bash install.sh cu128 or set T1_ENV." >&2; exit 1; }
[[ -s assets/t1.xml ]] || { echo "Missing assets/t1.xml. Use the validated local toy model (see assets/README.md)." >&2; exit 1; }
if grep -q 'SYNTHETIC_TEST_ONLY' assets/t1.xml && [[ "$mode" == train ]]; then
  echo "Synthetic test model found. Restore the validated T1 model before training." >&2
  exit 1
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MJLAB_WARP_QUIET="${MJLAB_WARP_QUIET:-1}"
variant="${PLANC_VARIANT:-B}"
device="${DEVICE:-cuda:0}"
if [[ "$mode" == test ]]; then
  exec "$python" -m pytest -q -s tests/test_plan.py tests/test_index.py tests/test_planc_update.py "$@"
fi
if [[ -z "${OUT:-}" ]]; then
  mkdir -p runs
  OUT="$(mktemp -d "runs/planc-$variant-$mode-XXXXXX")"
fi
printf 'Output directory: %s\n' "$OUT"
case "$mode" in
  smoke|train)
    extra=()
    if [[ "$mode" == smoke ]]; then
      extra=(--fixed-toys 16 --layout-seed 101 --iters 1)
    fi
    exec "$python" -u -m tools.strict_timed --variant "$variant" --device "$device" \
      --num-envs "${NUM_ENVS:-64}" --rollout 40 --seconds "${SECONDS_LIMIT:-3600}" \
      --budget 86400 --reward-profile trot-clearance --out "$OUT" "${extra[@]}" "$@"
    ;;
  eval)
    exec "$python" -u -m tools.paired --device "$device" --seeds 101 \
      --output "$OUT/episodes.jsonl" --trace-dir "$OUT/trace" "$@"
    ;;
  trace)
    exec "$python" -m tools.plan_trace --output "$OUT/seed101.png" "$@"
    ;;
esac
