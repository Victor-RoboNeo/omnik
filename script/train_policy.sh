#!/usr/bin/env bash
# Usage: bash script/train_policy.sh DATA_DIR --tag TAG [train-policy arguments...]
# Examples:
#   bash script/train_policy.sh /path/to/dataset --tag t1_v1 --steps 200000
#   bash script/train_policy.sh /path/to/dataset --tag t1_chunk5 --action-chunk 5 --steps 200000
#   bash script/train_policy.sh /path/to/dataset --tag t1_v1 --resume /path/to/policy.pt --steps 300000
# Optional environment overrides: PYTHON, ROBOT_CONFIG, WORLD_MODEL,
# DEVICE, NPROC_PER_NODE (policy supports multiple GPUs through torchrun).
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash $0 DATA_DIR --tag TAG [train-policy arguments...]" >&2
  exit 2
fi
if [[ "$1" == "--help" || "$1" == "-h" ]]; then
  echo "Usage: bash $0 DATA_DIR --tag TAG [train-policy arguments...]"
  echo "Input: DATA_DIR/joints; world model: output/checkpoints/TAG/world_model/world_model.pt"
  echo "Output: output/checkpoints/TAG/policy/policy.pt"
  echo "--action-chunk K: future active-joint goals per prediction (default: 1)"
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
output_dir="$project_dir/output/checkpoints/$tag/policy"
world_model="${WORLD_MODEL:-$project_dir/output/checkpoints/$tag/world_model/world_model.pt}"
shopt -s nullglob
trajectories=("$input_dir"/*.npz)
if [[ ${#trajectories[@]} -eq 0 ]]; then
  echo "No joint trajectory NPZ files in $input_dir. Run process_data.sh first." >&2
  exit 2
fi
if [[ ! -f "$world_model" ]]; then
  echo "World model not found: $world_model. Run train_wm.sh first or set WORLD_MODEL." >&2
  exit 2
fi
world_model="$(realpath -e -- "$world_model")"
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
# Policy training writes an online world_model.pt alongside policy.pt.
# Keep it separate from the pretrained world-model checkpoint.
if [[ "$world_model" == "$output_dir/world_model.pt" ]]; then
  echo "Policy output must differ from the pretrained world model directory." >&2
  exit 2
fi
nproc="${NPROC_PER_NODE:-1}"
if [[ ! "$nproc" =~ ^[1-9][0-9]*$ ]]; then
  echo "NPROC_PER_NODE must be a positive integer." >&2
  exit 2
fi
mkdir -p -- "$output_dir"
cd -- "$project_dir"
export PYTHONDONTWRITEBYTECODE=1
echo "Dataset: $input_dir"
echo "Robot: $robot_config"
echo "Pretrained world model: $world_model"
echo "Policy: $output_dir/policy.pt"
launcher=("$python_bin")
if [[ "$nproc" -gt 1 ]]; then
  launcher+=(-m torch.distributed.run --standalone "--nproc-per-node=$nproc")
fi
exec "${launcher[@]}" -m omnik.omni_ik train-policy \
  --dataset "$input_dir" \
  --robot-config "$robot_config" \
  --world-model "$world_model" \
  --output "$output_dir/policy.pt" \
  --device "${DEVICE:-cuda}" \
  "${training_args[@]}"
