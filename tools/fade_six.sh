#!/usr/bin/env bash
# Fixed-budget student landing study. OUT must be separate from the map study.
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/map_six.sh" --fade "$@"
