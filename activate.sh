#!/usr/bin/env bash
# Source this file after `palletizing.py configure` on each machine.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo 'Use: source ./activate.sh' >&2
    exit 1
fi

_gap_activate() {
    local gap_repo gap_data
    gap_repo="$(cd -- "$(dirname -- "$1")" && pwd)" || return 1
    if [[ ! -f "$gap_repo/.local/config.json" ]]; then
        echo 'Run the README setup and palletizing.py configure first.' >&2
        return 1
    fi
    gap_data="$(python3 - "$gap_repo/.local/config.json" <<'PY'
import json
from pathlib import Path
import sys

try:
    data = json.loads(Path(sys.argv[1]).read_text())['bindings']['DATA_ROOT']
    if not isinstance(data, str) or not Path(data).is_absolute():
        raise ValueError('DATA_ROOT must be an absolute path')
    print(data)
except (OSError, ValueError, KeyError, TypeError) as error:
    print(f'Invalid local setup; run palletizing.py configure: {error}', file=sys.stderr)
    sys.exit(1)
PY
    )" || return 1
    if [[ ! -f "$gap_data/config/environment.sh" || ! -f "$gap_data/envs/tools/bin/activate" ]]; then
        echo "Setup is incomplete at $gap_data; follow the README environment setup." >&2
        return 1
    fi
    source "$gap_data/config/environment.sh" || return 1
    source "$gap_data/envs/tools/bin/activate"
}

if _gap_activate "${BASH_SOURCE[0]}"; then
    unset -f _gap_activate
    return 0
else
    unset -f _gap_activate
    return 1
fi
