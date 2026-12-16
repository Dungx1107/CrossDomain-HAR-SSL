#!/usr/bin/env bash
set -euo pipefail
experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Existing completed seed 42 is reused, not trained again. Same four fixed splits.
for seed in 42 100 2024 7 99; do
    bash "${experiment_dir}/run.sh" --seed "${seed}" "$@"
done
