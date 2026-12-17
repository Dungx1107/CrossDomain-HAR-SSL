#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$script_dir/../.." && pwd)"
if [[ -n "${HAR_PYTHON:-}" ]]; then
    interpreter="$HAR_PYTHON"
elif [[ -x "$repo_dir/.venv/bin/python" ]]; then
    interpreter="$repo_dir/.venv/bin/python"
else
    interpreter=python3
fi
printf '[BOOT] method=%s | Python=%s | starting runner\n' "${1:-?}" "$interpreter"
exec "$interpreter" -u "$script_dir/_benchmark.py" "$@"
