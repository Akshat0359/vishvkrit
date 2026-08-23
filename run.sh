#!/usr/bin/env bash
# Vishvkrit/run.sh - multi-pipeline launcher.
#
# Clones engine_launcher at config.engine_launcher_ref to ~/.cache/engine_launcher/<ref>/,
# delegates pw-harness setup to engine_launcher, then execs the engine via
# `uv run --project <pwh> --with-editable <ygg> python -m engine_launcher.cli run`.
#
# Usage:
#   ./run.sh --config pipelines/<name>/config.yaml [--credentials <path>] [pass-through args...]
#   --credentials defaults to ./.credentials.yaml.

set -euo pipefail

unset HTTPS_PROXY https_proxy NODE_TLS_REJECT_UNAUTHORIZED

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

YGG_REPO="git@github.com:Akshat0359/engine_launcher.git"
YGG_CACHE_ROOT="$HOME/.cache/engine_launcher"
YGG_REF=""
CONFIG=""
CREDENTIALS="$SCRIPT_DIR/.credentials.yaml"
SMOKE_TEST=0
PASSTHROUGH=()

SHA_RE='^[a-f0-9]{7,40}$'

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)                  CONFIG="$2"; shift 2 ;;
        --credentials)             CREDENTIALS="$2"; shift 2 ;;
        --engine_launcher-ref|--ygg-ref) YGG_REF="$2"; shift 2 ;;
        --engine_launcher-repo)          YGG_REPO="$2"; shift 2 ;;
        --smoke-test)              SMOKE_TEST=1; shift ;;
        --help|-h)
            sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        --) shift; PASSTHROUGH+=("$@"); break ;;
        *) PASSTHROUGH+=("$1"); shift ;;
    esac
done

read_yaml_field() {
    python3 - "$1" "$2" <<'PYEOF'
import sys
try:
    import yaml
except ImportError:
    yaml = None

path, dotted = sys.argv[1], sys.argv[2]
parts = dotted.split(".")

if yaml is not None:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    cur = data
    for part in parts:
        if not isinstance(cur, dict):
            sys.exit(0)
        cur = cur.get(part)
        if cur is None:
            sys.exit(0)
    print(cur)
    sys.exit(0)

stack = []
for raw in open(path):
    line = raw.split("#", 1)[0].rstrip()
    if not line.strip() or line.lstrip().startswith("-") or ":" not in line:
        continue
    indent = len(line) - len(line.lstrip(" "))
    key, value = line.strip().split(":", 1)
    key = key.strip()
    value = value.strip()
    while stack and stack[-1][0] >= indent:
        stack.pop()
    current = [item[1] for item in stack] + [key]
    if current == parts and value:
        print(value.strip("\"'"))
        sys.exit(0)
    if not value:
        stack.append((indent, key))
PYEOF
}

ensure_clone() {
    local repo="$1" path="$2" ref="$3"
    if [[ -d "$path/.git" ]]; then
        [[ "$ref" =~ $SHA_RE ]] && return 0
        echo "[run.sh] updating $path to origin/$ref"
        git -C "$path" fetch --quiet origin "$ref"
        git -C "$path" reset --hard --quiet "origin/$ref"
    else
        echo "[run.sh] cloning $repo@$ref -> $path"
        mkdir -p "$(dirname "$path")"
        if [[ "$ref" =~ $SHA_RE ]]; then
            git clone --quiet "$repo" "$path"
            git -C "$path" checkout --quiet "$ref"
        else
            git clone --quiet --branch "$ref" "$repo" "$path"
        fi
    fi
}

if [[ -z "$CONFIG" ]]; then
    echo "[run.sh] --config is required. Available pipeline configs:" >&2
    find "$SCRIPT_DIR/pipelines" -maxdepth 2 -name config.yaml -print 2>/dev/null | sed 's#^#  #' >&2
    exit 1
fi

CONFIG="$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")"
[[ ! -f "$CONFIG" ]] && { echo "[run.sh] config not found: $CONFIG" >&2; exit 1; }
CREDENTIALS="$(cd "$(dirname "$CREDENTIALS")" && pwd)/$(basename "$CREDENTIALS")"
[[ ! -f "$CREDENTIALS" ]] && { echo "[run.sh] credentials not found: $CREDENTIALS" >&2; exit 1; }
if ! command -v uv >/dev/null 2>&1; then
    echo "[run.sh] uv not found on PATH. Install uv or add it to PATH before launching." >&2
    exit 127
fi
PIPELINE_DIR="$(dirname "$CONFIG")"
PIPELINE_CREDENTIALS="$PIPELINE_DIR/.credentials.yaml"
if [[ "$CREDENTIALS" != "$PIPELINE_CREDENTIALS" ]]; then
    install -m 600 "$CREDENTIALS" "$PIPELINE_CREDENTIALS"
fi

if [[ -z "$YGG_REF" ]]; then
    YGG_REF="${YGGDRASIL_REF:-$(read_yaml_field "$CONFIG" engine_launcher_ref || true)}"
    YGG_REF="${YGG_REF:-main}"
fi
YGG_PATH="$YGG_CACHE_ROOT/$YGG_REF"

PWH_PATH="$(read_yaml_field "$CONFIG" runner.pw_harness_path || true)"
PWH_PATH="${PWH_PATH:-$HOME/pw-harness}"
PWH_PATH="${PWH_PATH/#\~/$HOME}"

ensure_clone "$YGG_REPO" "$YGG_PATH" "$YGG_REF"

if (( SMOKE_TEST )); then
    exec uv run --project "$YGG_PATH" \
        python -m engine_launcher.cli setup --smoke-test --config "$CONFIG"
fi

echo "[run.sh] delegating pw-harness setup to engine_launcher"
uv run --project "$YGG_PATH" python -m engine_launcher.cli setup --config "$CONFIG"

echo "[run.sh] launching engine_launcher.cli (ygg=$YGG_PATH pwh=$PWH_PATH)"
exec uv run --project "$PWH_PATH" --with-editable "$YGG_PATH" \
    python -m engine_launcher.cli run --config "$CONFIG" "${PASSTHROUGH[@]}"
