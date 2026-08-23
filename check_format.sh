#!/usr/bin/env bash
# Wrapper around the Vishvkrit delivery quality gates checker.
#
# Usage:
#   check_format.sh <task_dir> [format-check args...]
#   check_format.sh <task_dir> --check-traces

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: $0 <task_dir> [format-check args...]" >&2
    exit 2
fi

TASK_DIR="$1"
shift
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_CANDIDATES=()
if [[ -n "${PYTHON:-}" ]]; then
    PYTHON_CANDIDATES+=("$PYTHON")
fi
PYTHON_CANDIDATES+=(python python3 python3.11)
PYTHON_BIN=""
for candidate in "${PYTHON_CANDIDATES[@]}"; do
    if ! command -v "$candidate" >/dev/null 2>&1; then
        continue
    fi
    if "$candidate" - <<'PY'
import sys

if sys.version_info < (3, 11):
    raise SystemExit(1)
PY
    then
        PYTHON_BIN="$candidate"
        break
    fi
done
if [[ -z "$PYTHON_BIN" ]]; then
    echo "error: quality_gates requires Python 3.11 or newer" >&2
    exit 127
fi

export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
exec "$PYTHON_BIN" -m quality_gates check "$TASK_DIR" "$@"
