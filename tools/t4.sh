#!/usr/bin/env bash
# A new dedicated T4 for one foreground run. Never take over an existing session.
set -euo pipefail
cd "$(dirname "$0")/.."
run=training
case "${1:-}" in
  --resume) run=resume; shift; test -s runs/latest.pt || { echo 'Missing runs/latest.pt' >&2; exit 2; } ;;
  --help|-h) echo "bash tools/t4.sh [--resume] [--include-mjcf] [--num-envs 64 --rollout 40 --iters 32]"; exit 0 ;;
esac
snapshot=()
if [[ ${1:-} == --include-mjcf ]]; then snapshot=(--include-mjcf); shift; fi
if ! command -v colab >/dev/null; then echo 'Install with uv tool install google-colab-cli' >&2; exit 2; fi
flow() { python3 tools/colab.py "$@"; }
if ! flow pack "${snapshot[@]}" | grep -Fx 'assets/t1.xml' >/dev/null; then
  echo 'Missing training XML. Use --include-mjcf for an authorized Colab run.' >&2
  exit 2
fi
flow start --gpu T4
cleanup() {
  local status=$?
  trap - EXIT
  if ! flow stop; then
    echo 'Could not verify release. Check git colab status and use git colab stop.' >&2
    exit 1
  fi
  exit "$status"
}
trap cleanup EXIT
flow push "${snapshot[@]}"
flow setup
if [[ $run == resume ]]; then
  flow resume "$@"
else
  flow train "$@"
fi
# Keep the VM for manual recovery if both download attempts fail.
if ! flow pull --metrics && ! flow pull --metrics; then
  trap - EXIT
  echo 'Download failed twice. VM remains active and uses compute units. Retry git colab pull --metrics, then git colab stop.' >&2
  exit 1
fi
