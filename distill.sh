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
    pair) shift; module=distill_pair ;;
    recover) shift; module=distill_pair; set -- --recover "$@" ;;
    fresh) shift; module=distill; set -- --fresh-mix --fast-distill "$@" ;;
    resume) shift; module=distill ;;
    play) shift; module=distill_play ;;
    *) exec "$py" -m forget_me_not.t1.distill_plan mixed --toy-root "$root" "$@" ;;
esac
exec "$py" -m "forget_me_not.t1.$module" --toy-root "$root" "$@"
