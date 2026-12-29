#!/usr/bin/env bash
# Run *one* synchronized four-GPU arm. Both machines must use the same SHA.
set -euo pipefail
if [[ $# -lt 5 ]]; then
  echo 'Usage: bash tools/run_critic_ab.sh A|B SRC SHA256 GPU_IDS OUT [--adv-weights NAV FALL TOY] [--run]' >&2
  exit 2
fi
case "$1" in
  A) mode=privileged ;;
  B) mode=privileged-split ;;
  *) echo "Choose either A or B" >&2; exit 2 ;;
esac
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ "$4" =~ ^[0-9]+,[0-9]+,[0-9]+,[0-9]+$ ]] || { echo 'Expected four comma-separated GPU IDs' >&2; exit 2; }
[[ ! -e "$5" && ! -L "$5" ]] || { echo 'Use a new output path' >&2; exit 2; }
cmd=(bash "$root/distill.sh" rl-finetune "$2" --source-sha256 "$3"
     --critic "$mode" --anticipate-toys --gpus "$4" --out "$5"
     --num-envs 640 --batch-envs 32 --iters 5000 --seed 82517 --lr 3e-5 --target-kl .02)
shift 5
if [[ ${1:-} == --adv-weights && $# -ge 4 ]]; then
  cmd+=(--adv-weights "$2" "$3" "$4")
  shift 4
fi
if [[ $# -gt 1 || ( $# == 1 && "${1:-}" != --run ) ]]; then
  echo 'Expected [--adv-weights NAV FALL TOY] [--run]' >&2
  exit 2
fi
if [[ -n "${MESH:-}" ]]; then cmd+=(--robot-mesh-dir "$MESH"); fi
"${cmd[@]}" --plan
if [[ "${1:-}" == --run ]]; then exec "${cmd[@]}"; fi
