#!/usr/bin/env bash
# One fresh V5 student. The default is a single local GPU. GPUS opts into synchronization.
set -euo pipefail
case "${1:-}" in
  ""|--plan|--run) ;;
  *) echo "Usage: bash tools/train_k_v5.sh [--plan|--run]" >&2; exit 2 ;;
esac
(( $# <= 1 )) || exit 2
: "${TEACHER:?Set TEACHER to the 96-toy Teacher V2 Trot Precision 5000 checkpoint}"
if [[ -n "${GPU:-}" && ( -n "${GPUS:-}" || ! "$GPU" =~ ^[0-9]+$ ) ]]; then
  echo "Set GPU to one physical index or set GPUS for a synchronized team" >&2
  exit 2
fi
devices=${GPUS:-${GPU:-0}}
teacher=$(realpath -e -- "$TEACHER")
extra=()
if [[ -n "${MESH:-}" ]]; then extra+=(--robot-mesh-dir "$(realpath -e -- "$MESH")"); fi
if [[ -n "${TEACHER_SHA256:-}" ]]; then extra+=(--teacher-sha256 "$TEACHER_SHA256"); fi
cd "$(dirname "$0")/.."
if [[ ! -s assets/t1.xml ]]; then echo "Missing private assets/t1.xml" >&2; exit 1; fi
out="${OUT:-$PWD/runs/k-v5-$(date +%Y%m%d-%H%M%S)}"
exec "${PY:-python3}" tools/mix_k_six.py --v5 --motion-k --trajectory-risk --variants full \
  --profile compact --teacher "$teacher" --teacher-iteration 5000 --teacher-toys 96 \
  --num-envs "${ENVS:-1024}" --until "${ITERS:-50000}" --seed 31517 "${extra[@]}" \
  --gpus "$devices" --out "$out" "${1:---plan}"
