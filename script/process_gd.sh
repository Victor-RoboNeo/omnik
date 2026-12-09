#!/usr/bin/env bash
# Usage: bash script/process_gd.sh DATASET_DIR [ROBOT_JSON]
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: bash $0 DATASET_DIR [ROBOT_JSON]" >&2
  exit 2
fi
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON:-$project_dir/.venv/bin/python}"
cd -- "$project_dir"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
exec "$python_bin" -m omnik.omni_ik.data.gd.pipeline "$@"
