#!/usr/bin/env bash
# Run manually. Supply a time budget in seconds and optionally a compatible cat-smooth checkpoint.
set -euo pipefail
if (( $# < 1 || $# > 2 )) || ! [[ "$1" =~ ^[1-9][0-9]{0,4}$ ]] || (( $1 > 86400 )); then
  echo 'Usage: bash tools/contact_course.sh SECONDS [TGI32_CAT_SMOOTH.pt]   (1..86400)' >&2
  exit 2
fi
init=()
if (( $# == 2 )); then
  [[ -s "$2" && -f "$2" ]] || { echo "Missing checkpoint: $2" >&2; exit 2; }
  init=(--init-from "$(realpath "$2")")
fi
cd "$(dirname "$0")/.."
[[ -x .venv/bin/python && -s assets/t1.xml ]] || { echo 'Install .venv and assets/t1.xml first.' >&2; exit 2; }
mkdir -p runs
out=$(mktemp -d "runs/cat-contact-$(date +%Y%m%d-%H%M%S)-XXXXXX")
echo "Output: $PWD/$out"
export IMAGINATION_BATCH="${IMAGINATION_BATCH:-4096}"
export IMAGINATION_MICROBATCH="${IMAGINATION_MICROBATCH:-$IMAGINATION_BATCH}"
echo "DR_PROFILE=${DR_PROFILE:-deploy} WAYPOINT_MODE=${WAYPOINT_MODE:-fan} IMAGINATION_MICROBATCH=$IMAGINATION_MICROBATCH"
exec .venv/bin/python -m tools.strict_timed \
  --waypoint-mode "${WAYPOINT_MODE:-fan}" \
  --gait cat-smooth --continue-on-contact --reward-profile stable-progress --dr-profile "${DR_PROFILE:-deploy}" --limit-n 0.5 \
  --device "${DEVICE:-cuda:0}" --num-envs "${NUM_ENVS:-2048}" --rollout 40 \
  --seconds "$1" --budget "$1" --out "$out" "${init[@]}"
