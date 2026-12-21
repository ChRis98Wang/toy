#!/usr/bin/env bash
# Keep the experimental launch command as an alias for this branch's default.
set -euo pipefail
exec bash "$(dirname "$0")/contact_course.sh" "$@"
