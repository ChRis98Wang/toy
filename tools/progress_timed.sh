#!/usr/bin/env bash
# Manual strict Trot training. Usage: bash tools/progress_timed.sh SECONDS [CHECKPOINT.pt]
set -euo pipefail
if (( $# < 1 || $# > 2 )) || ! [[ "$1" =~ ^[1-9][0-9]{0,4}$ ]] || (( $1 > 86400 )); then
  echo 'Usage: bash tools/progress_timed.sh SECONDS [CHECKPOINT.pt]   (1..86400)' >&2
  exit 2
fi
init=()
if (( $# == 2 )); then
  [[ -f "$2" && -s "$2" ]] || { echo "Missing checkpoint $2" >&2; exit 2; }
  init=(--init-from "$(realpath -- "$2")")
fi
cd "$(dirname "$0")/.."
envs=${NUM_ENVS:-512}
course=${STRICT_COURSE:-progressive}
[[ "$envs" =~ ^[1-9][0-9]*$ ]] || { echo 'NUM_ENVS must be positive.' >&2; exit 2; }
[[ "$course" == progressive || "$course" == classic ]] || { echo 'Use progressive or classic.' >&2; exit 2; }
[[ -x .venv/bin/python && -s assets/t1.xml ]] || { echo 'Install .venv and assets/t1.xml first.' >&2; exit 2; }
mkdir -p runs
out=$(mktemp -d "runs/trot-progress-$course-$(date +%Y%m%d-%H%M%S)-XXXXXX")
echo "Output: $PWD/$out"
export IMAGINATION_MICROBATCH="${IMAGINATION_MICROBATCH:-512}"
echo "DR_PROFILE=${DR_PROFILE:-deploy} WAYPOINT_MODE=${WAYPOINT_MODE:-fan} IMAGINATION_MICROBATCH=$IMAGINATION_MICROBATCH"
exec .venv/bin/python -m tools.strict_timed \
  --waypoint-mode "${WAYPOINT_MODE:-fan}" \
  --gait trot --reward-profile trot-clearance --strict-course "$course" --dr-profile "${DR_PROFILE:-deploy}" --limit-n 0.5 \
  --device "${DEVICE:-cuda:0}" --num-envs "$envs" --rollout 40 \
  --seconds "$1" --budget "$1" --out "$out" "${init[@]}"
