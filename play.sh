#!/usr/bin/env bash
# Interactive CPU simulation of the QYRO T1, independent of the Colab runtime.
set -euo pipefail
cd "$(dirname "$0")"
export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
exec ./tools/local.sh sim "$@"
