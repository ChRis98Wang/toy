#!/usr/bin/env bash
# Reproduce the fixed-budget toy-risk pilot locally, without a GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MJLAB_WARP_QUIET=1
py="${T1_PYTHON:-$PWD/.venv/bin/python}"
test -s assets/t1.xml && test -x "$py" || { echo 'Check assets/t1.xml and the local Python environment.' >&2; exit 1; }
case "${1:-pilot}" in
  pilot) iters=24; steps=900; seeds=({101..105}); reference=({201..210}) ;;
  smoke) iters=1; steps=4; seeds=(101); reference=(201) ;;
  *) echo "Usage: bash tools/risk_ab.sh [smoke|pilot]" >&2; exit 2 ;;
esac
mkdir -p runs
out="$(mktemp -d runs/risk-ab-XXXXXXXX)"
echo "Output: $out"
trap 'echo "Check $out/*.log for details" >&2' ERR
common=(--device cpu --limit-n 0.5 --dr-profile "${DR_PROFILE:-off}" --waypoint-mode "${WAYPOINT_MODE:-straight}")
modes=(off shadow expected)
checkpoints=()
for mode in "${modes[@]}"; do
  echo "Training $mode"
  "$py" -m tools.strict train "${common[@]}" --toys 16 --seed 7 --start-line-only \
    --num-envs 16 --rollout 40 --iters "$iters" --reward-profile trot-clearance \
    --wm-only-iters 0 --fpm-bootstrap 0 --toy-risk "$mode" --out "$out/$mode" >"$out/$mode.log" 2>&1
  checkpoints+=("$out/$mode/latest.pt")
done
echo "Comparing all policies on paired phases"
"$py" -m tools.strict eval "${common[@]}" --checkpoint "${checkpoints[@]}" \
  --toys 16 64 --seeds "${seeds[@]}" --steps "$steps" --no-trace --output "$out/pair.jsonl" >"$out/pair.log" 2>&1
for mode in shadow expected; do
  echo "Checking $mode calibration"
  score=("$py" -m tools.risk_eval "${common[@]}" --checkpoint "$out/$mode/latest.pt" --steps "$steps")
  "${score[@]}" --toys 16 --seeds "${seeds[@]}" --output "$out/$mode-16.json" >"$out/$mode-16.log" 2>&1
  "${score[@]}" --controller reference --toys 64 --seeds "${reference[@]}" \
    --output "$out/ref-$mode.json" >"$out/ref-$mode.log" 2>&1
done
"$py" - "$out" <<'PY'
import json
import sys
from pathlib import Path

import torch

out = Path(sys.argv[1])
modes = ("off", "shadow", "expected")
off, shadow = [torch.load(out / m / "latest.pt", map_location="cpu", weights_only=True)["learner"]
               for m in modes[:2]]
for model in ("wm", "policy", "critic", "fpm"):
    torch.testing.assert_close(off[model], shadow[model], atol=0, rtol=0)
print("Shadow matches all four baseline networks.")
rows = [json.loads(line) for line in (out / "pair.jsonl").read_text().splitlines()]
for group in json.loads((out / "pair-summary.json").read_text())["groups"]:
    if group["phase"] != "all" or group["controller_mode"] != "policy":
        continue
    i, toys = group["checkpoint_index"], group["toys"]
    steps = sum(r["steps"] for r in rows if r["toys"] == toys and r["checkpoint_index"] == i)
    x = group["mean_x_m"]
    speed = x * group["episodes"] / (.02 * steps)
    print(f"{toys:3d} {modes[i]:8s} x={x:.3f} m  vx={speed:.4f} m/s", group["reason_counts"])
for name in ("shadow-16", "expected-16", "ref-shadow", "ref-expected"):
    wm = json.loads((out / f"{name}.json").read_text())["wm"]
    print(name, {k: wm[k] for k in ("positives", "steps", "brier", "constant_rate_brier")})
print("Output:", out)
PY
