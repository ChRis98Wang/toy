#!/usr/bin/env bash
# Fresh RL from a complete Action-Risk-Full distillation snapshot.
set -euo pipefail
case "${1:---plan}" in --plan|--run) ;; *) exit 2 ;; esac
(( $# <= 1 )) || exit 2
: "${SRC:?Set SRC to a pinned Action-Risk-Full distilled latest.pt}"
: "${GPUS:?Set GPUS to four idle physical devices}"
: "${OUT:?Set OUT to a new RL run directory}"
src=$(realpath -e -- "$SRC")
sha=$(sha256sum -- "$src" | cut -d' ' -f1)
root=$(cd "$(dirname "$0")/.." && pwd)
# Fail before reserving any device if given an inference-only checkpoint,
# a previous RL run, Concat weights, or a different action-risk version.
PYTHONPATH="$root/student:$root${PYTHONPATH:+:$PYTHONPATH}" "${PY:-python3}" - "$src" "$sha" <<'PY'
import sys
from pathlib import Path
from forget_me_not.t1 import distill, rl_finetune
_, ck = distill.read_student(Path(sys.argv[1]))
if (ck["sha256"] != sys.argv[2] or rl_finetune.experiment(ck) != "Action-Risk-Full"
        or "rl_finetune" in ck["config"] or "head" not in ck.get("action_risk", {})):
    raise SystemExit("Expected original Action-Risk-Full distillation latest.pt including the fitted risk head")
print("Action-Risk-Full", ck["iteration"], ck["sha256"], flush=True)
PY
flags=()
if [[ ${1:-} == --run ]]; then flags+=(--run); fi
exec bash "$root/tools/run_critic_ab.sh" B "$src" "$sha" "$GPUS" "$OUT" \
    --adv-weights "${NAV_WEIGHT:-1}" "${FALL_WEIGHT:-1}" "${TOY_WEIGHT:-1.25}" "${flags[@]}"
