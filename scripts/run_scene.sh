#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 DATASET/SCENE [run options...]" >&2
    exit 2
fi

SCENE="$1"
shift
exec lego run "${SCENE}" "$@"
