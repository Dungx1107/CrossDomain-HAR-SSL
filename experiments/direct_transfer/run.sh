#!/usr/bin/env bash
set -euo pipefail

# Run with bash; the repository may live in a read-only Kaggle input dataset.
experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd -- "${experiment_dir}/../.." && pwd)"
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1

python_bin="${PYTHON_BIN:-python}"
checkpoint_root="${CHECKPOINT_ROOT:-${project_dir}/checkpoints/ssl_pretrain}"
result_dir="${RESULT_DIR:-/kaggle/working/outputs_evaluation/direct_transfer}"

args=(--checkpoint-root "${checkpoint_root}" --output "${result_dir}")
if [[ -n "${PROCESSED_ROOT:-}" ]]; then
    args+=(--processed-root "${PROCESSED_ROOT}")
fi

exec "${python_bin}" -u "${experiment_dir}/run.py" "${args[@]}" "$@"
