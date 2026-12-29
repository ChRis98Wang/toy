#!/usr/bin/env bash
# One fresh T1 simulation, on one idle GPU. With no flags the launcher only preflights.
set -euo pipefail
case "${1:-}" in
  ""|--run) ;;
  *) echo "Usage: bash tools/train_k_trajectory.sh [--run]" >&2; exit 2 ;;
esac
(( $# <= 1 )) || exit 2
: "${TEACHER:?Set TEACHER to the original 96-toy Trot Precision 24361 checkpoint}"
: "${GPU:?Set GPU to one idle physical GPU index}"
teacher=$(realpath -e -- "$TEACHER")
mesh=()
if [[ -n "${MESH:-}" ]]; then mesh=(--robot-mesh-dir "$(realpath -e -- "$MESH")"); fi
cd "$(dirname "$0")/.."
if [[ ! -s assets/t1.xml ]]; then echo "Missing private assets/t1.xml" >&2; exit 1; fi
out="${OUT:-$PWD/runs/k-trajectory-risk-$(date +%Y%m%d-%H%M%S)}"
echo "K-Motion Full · trajectory_toy_sole_leg_hard_v3 · ${PROFILE:-compact} · $out"
exec "${PY:-python3}" tools/mix_k_six.py --motion-k --trajectory-risk --variants full \
  --profile "${PROFILE:-compact}" \
  --teacher "$teacher" --teacher-iteration 24361 --teacher-toys 96 \
  --num-envs "${ENVS:-1024}" --until 50000 --seed 31517 "${mesh[@]}" \
  --gpus "$GPU" --out "$out" "$@"
