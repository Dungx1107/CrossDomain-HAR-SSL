#!/usr/bin/env bash
# Compatibility entry point; the canonical script is swav/run.sh.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$script_dir/swav/run.sh" "$@"
