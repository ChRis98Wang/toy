#!/usr/bin/env bash
# MODE=paired: one fresh control and one guided student. MODE=sync: one shared guided student.
set -euo pipefail
case "${1:-}" in
  ""|--plan|--run) ;;
  *) echo "Usage: MODE=paired|sync bash tools/train_k_v4.sh [--plan|--run]" >&2; exit 2 ;;
esac
(( $# <= 1 )) || exit 2
: "${TEACHER:?Set TEACHER to the 96-toy Teacher V2 Trot Precision 5000 checkpoint}"
: "${GPUS:?Set GPUS to exactly two idle physical GPU indices}"
teacher=$(realpath -e -- "$TEACHER")
mode=${MODE:-sync}
case "$mode" in
  paired|sync) ;;
  *) echo "Choose MODE=paired or MODE=sync" >&2; exit 2 ;;
esac
extra=()
if [[ -n "${MESH:-}" ]]; then extra+=(--robot-mesh-dir "$(realpath -e -- "$MESH")"); fi
if [[ -n "${TEACHER_SHA256:-}" ]]; then extra+=(--teacher-sha256 "$TEACHER_SHA256"); fi
cd "$(dirname "$0")/.."
if [[ ! -s assets/t1.xml ]]; then echo "Missing private assets/t1.xml" >&2; exit 1; fi
out="${OUT:-$PWD/runs/k-v4-$mode-$(date +%Y%m%d-%H%M%S)}"
exec "${PY:-python3}" tools/mix_k_six.py --v4 "$mode" --motion-k --trajectory-risk --variants full \
  --profile compact --teacher "$teacher" --teacher-iteration 5000 --teacher-toys 96 \
  --num-envs "${ENVS:-1024}" --until "${ITERS:-50000}" --seed 31517 "${extra[@]}" \
  --gpus "$GPUS" --out "$out" "${1:---plan}"
