#!/usr/bin/env bash
# Start a fresh simulation with the dense, four-beat cat actor.
set -euo pipefail
if (( $# != 1 )) || ! [[ "$1" =~ ^[1-9][0-9]{0,4}$ ]] || (( $1 > 86400 )); then
  echo 'Usage: bash tools/precision_course.sh SECONDS   (1..86400)' >&2
  exit 2
fi
cd "$(dirname "$0")/.."
[[ -x .venv/bin/python && -s assets/t1.xml ]] || { echo 'Install .venv and assets/t1.xml first.' >&2; exit 2; }
mkdir -p runs
out=$(mktemp -d "runs/cat-precision-$(date +%Y%m%d-%H%M%S)-XXXXXX")
echo "Output: $PWD/$out"
exec .venv/bin/python -m tools.strict_timed \
  --gait cat-smooth --continue-on-contact --reward-profile stable-progress --dr-profile off --limit-n 0.5 \
  --device "${DEVICE:-cuda:0}" --num-envs "${NUM_ENVS:-512}" --rollout 40 \
  --seconds "$1" --budget "$1" --out "$out"
