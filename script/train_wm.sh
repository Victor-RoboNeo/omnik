#!/usr/bin/env bash
# Usage: bash script/train_wm.sh DATA_DIR --tag TAG [train-world-model arguments...]
# Examples:
#   bash script/train_wm.sh /path/to/dataset --tag t1_v1 --steps 10000
# Optional environment overrides: PYTHON, ROBOT_CONFIG, DEVICE.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash $0 DATA_DIR --tag TAG [train-world-model arguments...]" >&2
  exit 2
fi
if [[ "$1" == "--help" || "$1" == "-h" ]]; then
  echo "Usage: bash $0 DATA_DIR --tag TAG [train-world-model arguments...]"
  echo "Input: DATA_DIR/joints; output: output/checkpoints/TAG/world_model/world_model.pt"
  exit 0
fi
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
data_dir="$(realpath -e -- "$1")"
shift
tag=""
training_args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag)
      if [[ $# -lt 2 || "$2" == --* ]]; then
        echo "--tag requires a value." >&2
        exit 2
      fi
      tag="$2"
      shift 2
      ;;
    --tag=*) tag="${1#--tag=}"; shift ;;
    --output|--output=*) echo "Output is selected by --tag; do not pass --output." >&2; exit 2 ;;
    *) training_args+=("$1"); shift ;;
  esac
done
if [[ -z "$tag" || "$tag" == "." || "$tag" == ".." || "$tag" == */* ]]; then
  echo "--tag is required and must be a single directory name." >&2
  exit 2
fi
python_bin="${PYTHON:-$project_dir/.venv/bin/python}"
input_dir="$data_dir/joints"
output_dir="$project_dir/output/checkpoints/$tag/world_model"
shopt -s nullglob
trajectories=("$input_dir"/*.npz)
if [[ ${#trajectories[@]} -eq 0 ]]; then
  echo "No joint trajectory NPZ files in $input_dir. Run process_data.sh first." >&2
  exit 2
fi
robot_config="${ROBOT_CONFIG:-}"
if [[ -z "$robot_config" ]]; then
  robot_config="$("$python_bin" - "$data_dir/check/build2/summary.json" "$project_dir/src/omnik/ik_gen/examples/bi_home.json" <<'PY'
import json
import sys
from pathlib import Path
report = Path(sys.argv[1])
print(json.loads(report.read_text())['robot_config'] if report.is_file() else sys.argv[2])
PY
)"
fi
robot_config="$(realpath -e -- "$robot_config")"
mkdir -p -- "$output_dir"
cd -- "$project_dir"
export PYTHONDONTWRITEBYTECODE=1
echo "Dataset: $input_dir"
echo "Robot: $robot_config"
echo "World model: $output_dir/world_model.pt"
exec "$python_bin" -m omnik.omni_ik train-world-model \
  --dataset "$input_dir" \
  --robot-config "$robot_config" \
  --output "$output_dir/world_model.pt" \
  --device "${DEVICE:-cuda}" \
  "${training_args[@]}"
