#!/usr/bin/env bash
# One Toy checkout supplies the teacher environment and FMN student.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
py="${PY:-python3}"
export PYTHONNOUSERSITE=1 PYTHONSAFEPATH=1
export PYTHONPATH="$root/student:$root${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
case "${1:-}" in
    spatial-actor) shift; exec "$py" -m tools.fork_risk_map --spatial-actor --run "$@" ;;
    single-lock) shift; exec "$py" -m tools.fork_risk_map --single-lock --run "$@" ;;
    export-onnx) shift; exec "$py" -m forget_me_not.t1.export_onnx "$@" ;;
    check-deploy) shift; exec "$py" -m forget_me_not.t1.deploy_check "$@" ;;
    pair) shift; module=distill_pair ;;
    recover) shift; module=distill_pair; set -- --recover "$@" ;;
    fresh) shift; module=distill; set -- --adaptive-mix --fresh-mix --fast-distill "$@" ;;
    fresh-k) shift; module=distill; set -- --fresh-k "$@" ;;
    risk-wide) shift; module=distill; set -- --adaptive-mix --fast-distill --wide-risk --init-student "$@" ;;
    mix-i) shift; module=distill; set -- --mix-i --adaptive-mix --fast-distill --wide-risk --risk-field --init-student "$@" ;;
    risk-field) shift; module=distill; set -- --adaptive-mix --fast-distill --wide-risk --risk-field --init-student "$@" ;;
    upgrade) shift; module=distill; set -- --adaptive-mix --fast-distill --init-student "$@" ;;
    v5-direct) shift; module=rl_finetune; set -- --v5-direct "$@" ;;
    rl-gait) shift; module=rl_finetune; set -- --direct-gait "$@" ;;
    rl-finetune) shift; module=rl_finetune ;;
    finetune) shift; module=distill; set -- --adaptive-mix --fast-distill --ppo-from "$@" ;;
    legacy) shift; module=distill; set -- --legacy-mix --fresh-mix --fast-distill "$@" ;;
    eval) shift; module=distill; set -- --eval-student "$@" ;;
    resume) shift; module=distill ;;
    play) shift; module=distill_play ;;
    *) exec "$py" -m forget_me_not.t1.distill_plan mixed --toy-root "$root" "$@" ;;
esac
exec "$py" -m "forget_me_not.t1.$module" --toy-root "$root" "$@"
