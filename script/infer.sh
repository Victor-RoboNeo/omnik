#!/usr/bin/env bash
# Usage: bash script/infer.sh CKPT H5 [ROBOT_JSON]
# Convert one raw H5 with the same 60 Hz EEF split used for training, predict
# joint commands from that NPZ, then play them in the mjlab viser viewer.
# Optional environment settings: PYTHON, DEVICE, SPLIT_CM, SPLIT_DEG, OUTPUT_DIR.
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: bash $0 CKPT H5 [ROBOT_JSON]" >&2
  exit 2
fi
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON:-$project_dir/.venv/bin/python}"
checkpoint="$(realpath -e -- "$1")"
episode="$(realpath -e -- "$2")"
robot_config="$(realpath -e -- "${3:-$project_dir/src/omnik/ik_gen/examples/bi_home.json}")"
if [[ "$episode" != *.h5 ]]; then
  echo "Input must be one .h5 episode: $episode" >&2
  exit 2
fi
split_cm="${SPLIT_CM:-2}"
split_deg="${SPLIT_DEG:-3}"
device="${DEVICE:-cuda}"
stem="$(basename -- "$episode" .h5)"
ckpt_stem="$(basename -- "$checkpoint")"
ckpt_stem="${ckpt_stem%.pt}"
run_dir="${OUTPUT_DIR:-$project_dir/output/infer/$ckpt_stem/$stem}"
mkdir -p -- "$run_dir"
eef_npz="$run_dir/eef.npz"
command_npz="$run_dir/command.npz"
cd -- "$project_dir"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

echo "[1/3] Convert H5 to training EEF NPZ: 60 Hz split, ${split_cm} cm / ${split_deg} degrees"
"$python_bin" -m omnik.ik_gen trans \
  --input "$episode" --keys left_pose right_pose \
  --threshold-cm "$split_cm" --rotation-deg "$split_deg" \
  --output "$eef_npz" --force

echo "[2/3] Infer joint commands"
"$python_bin" -m omnik.omni_ik infer \
  --robot "$robot_config" --policy "$checkpoint" \
  --input "$eef_npz" --output "$command_npz" \
  --device "$device" --force

echo "[3/3] Play in mjlab"
echo "EEF trajectory: $eef_npz"
echo "Joint commands: $command_npz"
"$python_bin" -m omnik.omni_ik.policy.play \
  --robot "$robot_config" --command "$command_npz"
