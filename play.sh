#!/usr/bin/env bash
# Interactive CPU simulation of the QYRO T1, independent of the Colab runtime.
set -euo pipefail
cd "$(dirname "$0")"
echo "Legacy mjlab teacher / clock + IK replay. For STUDENT ONLY use bash distill.sh play --checkpoint student.pt" >&2
export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
exec ./tools/local.sh sim "$@"
