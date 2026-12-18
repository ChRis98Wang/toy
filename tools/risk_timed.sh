#!/usr/bin/env bash
# Manual simulation launch. Usage: bash tools/risk_timed.sh BUDGET_SECONDS [expected|shadow|off] [CHECKPOINT.pt]
# For a short CPU check: DEVICE=cpu NUM_ENVS=16 bash tools/risk_timed.sh 30
set -euo pipefail
if (( $# < 1 || $# > 3 )); then
  echo "Usage: bash tools/risk_timed.sh BUDGET_SECONDS [expected|shadow|off] [CHECKPOINT.pt]" >&2
  exit 2
fi
budget=$1
mode=${2-expected}
case "$mode" in
  expected|shadow|off) ;;
  *) echo "Choose expected, shadow or off" >&2; exit 2 ;;
esac
if ! [[ "$budget" =~ ^[1-9][0-9]{0,4}$ ]] || (( budget > 86400 )); then
  echo "Budget must be 1 to 86400 whole seconds" >&2
  exit 2
fi
device=${DEVICE:-cuda:0}
init=()
if (( $# == 3 )); then
  [[ -f "$3" && -s "$3" ]] || { echo "Missing checkpoint $3" >&2; exit 2; }
  init=(--init-from "$(realpath -- "$3")")
fi
cd "$(dirname "$0")/.."
envs=${NUM_ENVS:-2048}
if [[ ! -x .venv/bin/python || ! -s assets/t1.xml ]]; then
  echo "Check .venv/bin/python and assets/t1.xml in the Toy worktree" >&2
  exit 1
fi
mkdir -p runs
out=$(mktemp -d "runs/risk-$mode-$(date +%Y%m%d-%H%M%S)-XXXXXX")
echo "Output: $out"
export IMAGINATION_BATCH="${IMAGINATION_BATCH:-4096}"
export IMAGINATION_MICROBATCH="${IMAGINATION_MICROBATCH:-$IMAGINATION_BATCH}"
echo "DR_PROFILE=${DR_PROFILE:-deploy} WAYPOINT_MODE=${WAYPOINT_MODE:-fan} IMAGINATION_MICROBATCH=$IMAGINATION_MICROBATCH"
exec .venv/bin/python -m tools.strict_timed \
  --waypoint-mode "${WAYPOINT_MODE:-fan}" \
  --device "$device" --num-envs "$envs" --rollout 40 \
  --toy-risk "$mode" --reward-profile trot-clearance \
  --dr-profile "${DR_PROFILE:-deploy}" --limit-n 0.5 --seconds "$budget" --budget "$budget" --out "$out" "${init[@]}"
