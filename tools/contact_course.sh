#!/usr/bin/env bash
# Run manually. Supply a time budget in seconds and optionally a compatible cat-smooth direct_joint_v1 checkpoint.
set -euo pipefail
if (( $# < 1 || $# > 2 )) || ! [[ "$1" =~ ^[1-9][0-9]{0,4}$ ]] || (( $1 > 86400 )); then
  echo 'Usage: bash tools/contact_course.sh SECONDS [CAT_DIRECT_JOINT.pt]   (1..86400)' >&2
  exit 2
fi
init=()
if (( $# == 2 )); then
  [[ -s "$2" && -f "$2" ]] || { echo "Missing checkpoint: $2" >&2; exit 2; }
  init=(--init-from "$(realpath "$2")")
fi
cd "$(dirname "$0")/.."
[[ -x .venv/bin/python && -s assets/t1.xml ]] || { echo 'Install .venv and assets/t1.xml first.' >&2; exit 2; }
course="${CONTACT_COURSE:-progressive}"
mkdir -p runs
out=$(mktemp -d "runs/direct-cat-wheel-$(date +%Y%m%d-%H%M%S)-XXXXXX")
echo "Cat (cat-smooth) | wheel WM | WM+FPM 300 / fixed scans 1500 | direct_joint_v1 | continue-on-contact | $course | forward_start=true | $PWD/$out"
export IMAGINATION_BATCH="${IMAGINATION_BATCH:-4096}"
export IMAGINATION_MICROBATCH="${IMAGINATION_MICROBATCH:-$IMAGINATION_BATCH}"
echo "DR_PROFILE=${DR_PROFILE:-deploy} WAYPOINT_MODE=${WAYPOINT_MODE:-fan} IMAGINATION_MICROBATCH=$IMAGINATION_MICROBATCH"
exec .venv/bin/python -m tools.strict_timed \
  --waypoint-mode "${WAYPOINT_MODE:-fan}" \
  --continue-on-contact --contact-course "$course" --reward-profile trot-clearance --dr-profile "${DR_PROFILE:-deploy}" --limit-n 0.5 \
  --device "${DEVICE:-cuda:0}" --num-envs "${NUM_ENVS:-2048}" --rollout 40 \
  --seconds "$1" --budget "$1" --out "$out" "${init[@]}"
