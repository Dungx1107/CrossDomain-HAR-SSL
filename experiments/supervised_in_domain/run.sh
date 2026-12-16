#!/usr/bin/env bash
set -euo pipefail
experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd -- "${experiment_dir}/../.." && pwd)"
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1
python_bin="${PYTHON_BIN:-python}"
result_dir="${RESULT_DIR:-${project_dir}/outputs_evaluation/supervised_in_domain}"
args=(--output "${result_dir}")
if [[ -n "${PROCESSED_ROOT:-}" ]]; then
    args+=(--processed-root "${PROCESSED_ROOT}")
fi
# Four domains, one seed each; CLI arguments may override defaults for smoke tests.
exec "${python_bin}" -u "${experiment_dir}/run.py" "${args[@]}" "$@"
