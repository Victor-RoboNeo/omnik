#!/usr/bin/env bash
# Usage: bash script/process_mjlab_gpu.sh INPUT_H5_OR_DIR OUTPUT_DIR [ROBOT_JSON]
# Run inside a GPU allocation. INPUT may also be a dataset containing data_h5/.
# Optional settings: PYTHON, SPLIT_CM, SPLIT_DEG, SOURCE_FPS, FPS, CANDIDATES, TOP_K,
# ATTEMPTS_PER_FRAME, PASSES, RETRY_ROUNDS, RETRY_WINDOW, GPU_BATCH_SIZE,
# MAX_TRANSITIONS, FRAME_CM, FRAME_DEG, NODE_MM, NODE_DEG, SAMPLE_MM, SAMPLE_DEG, SEED.
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: bash $0 INPUT_H5_OR_DIR OUTPUT_DIR [ROBOT_JSON]" >&2
  exit 2
fi
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
raw_source="$(realpath -e -- "$1")"
output_dir="$(realpath -m -- "$2")"
robot_config="$(realpath -e -- "${3:-$project_dir/src/omnik/ik_gen/examples/bi_home.json}")"
python_bin="${PYTHON:-$project_dir/.venv/bin/python}"
[[ ! -d "$raw_source/data_h5" ]] || raw_source="$raw_source/data_h5"
if [[ ! -f "$raw_source" && ! -d "$raw_source" ]]; then
  echo "Input must be an H5 file or directory: $raw_source" >&2
  exit 2
fi
if [[ -e "$output_dir" ]]; then
  echo "Use a new output directory: $output_dir" >&2
  exit 2
fi

split_cm="${SPLIT_CM:-2}"
split_deg="${SPLIT_DEG:-3}"
source_fps="${SOURCE_FPS:-60}"
fps="${FPS:-30}"
frame_cm="${FRAME_CM:-4}"
frame_deg="${FRAME_DEG:-7}"
node_mm="${NODE_MM:-15}"
node_deg="${NODE_DEG:-1}"
sample_mm="${SAMPLE_MM:-3}"
sample_deg="${SAMPLE_DEG:-0.5}"
frame_step_m="$(awk -v cm="$frame_cm" 'BEGIN { printf "%.9f", cm / 100 }')"
node_tolerance_m="$(awk -v mm="$node_mm" 'BEGIN { printf "%.9f", mm / 1000 }')"
sample_radius_m="$(awk -v mm="$sample_mm" 'BEGIN { printf "%.9f", mm / 1000 }')"
npz_dir="$output_dir/npz"
trans_output="$npz_dir"
if [[ -f "$raw_source" ]]; then
  filename="$(basename -- "$raw_source")"
  trans_output="$npz_dir/${filename%.*}.npz"
fi
cd -- "$project_dir"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MUJOCO_GL="${MUJOCO_GL:-disable}"
mkdir -p -- "$(dirname -- "$output_dir")"
mkdir -- "$output_dir"
mkdir -- "$npz_dir"

build_command=(
  "$python_bin" -u -m omnik.omni_ik build_mjlab_gpu
  --robot "$robot_config" --input "$trans_output" --input-basis robot
  --output "$output_dir/solve" --fps "$fps"
  --candidates "${CANDIDATES:-8}" --top-k "${TOP_K:-1}"
  --attempts-per-frame "${ATTEMPTS_PER_FRAME:-64}" --passes "${PASSES:-2}"
  --retry-rounds "${RETRY_ROUNDS:-3}" --retry-window "${RETRY_WINDOW:-2}"
  --gpu-batch-size "${GPU_BATCH_SIZE:-256}"
  --max-transitions "${MAX_TRANSITIONS:-10000000}"
  --max-frame-position-step "$frame_step_m" --max-frame-orientation-step-deg "$frame_deg"
  --position-tolerance "$node_tolerance_m" --orientation-tolerance-deg "$node_deg"
  --position-radius "$sample_radius_m" --orientation-radius-deg "$sample_deg"
  --seed "${SEED:-0}"
)
"$python_bin" - "$output_dir/manifest.json" "$raw_source" "$trans_output" \
  "$robot_config" "$split_cm" "$split_deg" "$source_fps" \
  "$frame_cm" "$frame_deg" "$node_mm" "$node_deg" "$sample_mm" "$sample_deg" \
  "${build_command[@]}" <<'PY'
import datetime
import json
import sys
from pathlib import Path

(manifest, source, converted, robot, split_cm, split_deg, source_fps,
 frame_cm, frame_deg, node_mm, node_deg, sample_mm, sample_deg, *command) = sys.argv[1:]
record = {
    "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "repository": str(Path.cwd()),
    "input": converted,
    "robot_config": robot,
    "command": command,
    "whole_episode_requested": True,
    "preprocessing": {
        "source_h5": source,
        "threshold_cm": float(split_cm),
        "rotation_deg": float(split_deg),
        "source_fps": float(source_fps),
        "output_dt_s": 1.0 / float(source_fps),
    },
    "inter_frame_limits": {
        "position_m": float(frame_cm) / 100.0,
        "orientation_deg": float(frame_deg),
        "scope": "adjacent targets and actual FK endpoints",
    },
    "position_tolerance_m": float(node_mm) / 1000.0,
    "orientation_tolerance_deg": float(node_deg),
    "position_sampling_radius_m": float(sample_mm) / 1000.0,
    "orientation_sampling_radius_deg": float(sample_deg),
}
Path(manifest).write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
PY

echo "[1/2] trans deltas: ${split_cm} cm / ${split_deg} degrees, explicit ${source_fps} Hz split clock"
"$python_bin" -u -m omnik.omni_ik.data.mjlab_gpu_trajectory \
  --input "$raw_source" --source-fps "$source_fps" \
  --threshold-cm "$split_cm" --rotation-deg "$split_deg" \
  --output "$trans_output" > "$output_dir/trans_run.json"

echo "[2/2] build_mjlab_gpu: ${fps} Hz, adjacent EEF <= ${frame_cm} cm / ${frame_deg} degrees; per-frame error <= ${node_mm} mm / ${node_deg} degrees; proposal radius ${sample_mm} mm / ${sample_deg} degrees"
build_status=0
"${build_command[@]}" > "$output_dir/build_run.json" || build_status=$?
printf '%s\n' "$build_status" > "$output_dir/build_exit_code.txt"
echo "Parameters: $output_dir/manifest.json"
echo "EEF trajectories: $npz_dir"
echo "Build summary: $output_dir/solve/summary.json"
exit "$build_status"
