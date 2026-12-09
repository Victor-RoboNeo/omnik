#!/usr/bin/env bash
# Usage: bash script/process_old.sh DATASET_DIR [ROBOT_JSON]
# DATASET_DIR contains *.h5, or contains a data_h5/ folder.
# Same check and 60 Hz split as process_data.sh. The joint solve is the old
# workspace-library build plus absolute-pose search, not build2.
# Optional environment settings: PYTHON, THRESHOLD_CM, CHECK_ROTATION_DEG,
# SPLIT_CM, SPLIT_DEG, LIBRARY, SAMPLES, POSITION_TOLERANCE, ORIENTATION_DEG,
# TOP_K, CANDIDATES, RETRIEVAL_COUNT, BEAM_WIDTH, NODES.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: bash $0 DATASET_DIR [ROBOT_JSON]" >&2
  exit 2
fi
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
dataset_dir="$(realpath -e -- "$1")"
python_bin="${PYTHON:-$project_dir/.venv/bin/python}"
robot_config="$(realpath -e -- "${2:-$project_dir/src/omnik/ik_gen/examples/bi_home.json}")"
library="${LIBRARY:-$project_dir/outputs/ik_gen/bi_home_library_200k.npz}"
raw_dir="$dataset_dir"
[[ ! -d "$dataset_dir/data_h5" ]] || raw_dir="$dataset_dir/data_h5"
check_dir="$dataset_dir/check"
joints_dir="$dataset_dir/joints"
npz_dir="$check_dir/npz"
check_rotation_deg="${CHECK_ROTATION_DEG:-6}"
split_hz=60
solve_hz=30
split_cm="${SPLIT_CM:-1}"
split_deg="${SPLIT_DEG:-2}"
# Old search accepts the absolute hand pose, not a local-delta miss.
position_tolerance="${POSITION_TOLERANCE:-0.03}"
orientation_deg="${ORIENTATION_DEG:-5}"
position_cm="$(awk -v metres="$position_tolerance" 'BEGIN { printf "%.6g", metres * 100 }')"
cd -- "$project_dir"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

shopt -s nullglob
raw_files=("$raw_dir"/*.h5)
if [[ ${#raw_files[@]} -eq 0 ]]; then
  echo "No top-level H5 files in $raw_dir" >&2
  exit 2
fi
for directory in "$npz_dir" "$joints_dir"; do
  existing=("$directory"/*.npz)
  if [[ ${#existing[@]} -gt 0 ]]; then
    echo "Output already contains NPZ files: $directory. Move the previous outputs before rerunning." >&2
    exit 2
  fi
done
mkdir -p -- "$check_dir" "$npz_dir" "$joints_dir"
work_dir="$(mktemp -d /tmp/omnik-process-old.XXXXXX)"
trap 'rm -rf -- "$work_dir"' EXIT
mkdir -- "$work_dir/raw"
for recording in "${raw_files[@]}"; do
  ln -s -- "$recording" "$work_dir/raw/$(basename -- "$recording")"
done

echo "[1/3] Check H5 jumps"
check_status=0
"$python_bin" -m omnik.omni_ik check-data \
  --input "$work_dir/raw" --output "$check_dir/check_report.json" \
  --threshold-cm "${THRESHOLD_CM:-10}" --max-dt-ms 33.333333333333336 \
  --rotation-deg "$check_rotation_deg" > "$check_dir/check_summary.json" || check_status=$?
if [[ $check_status -gt 1 || ! -f "$check_dir/check_report.json" ]]; then
  exit "${check_status:-1}"
fi
"$python_bin" - "$check_dir/check_report.json" "$raw_dir" <<'PY'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1])
report = json.loads(path.read_text())
report['input_dir'] = sys.argv[2]
path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
PY

echo "[2/3] Convert H5 to trajectory NPZ: ${split_hz} Hz split, ${split_cm} cm / ${split_deg} degrees"
trans_status=0
"$python_bin" -m omnik.ik_gen trans \
  --input "$work_dir/raw" --keys left_pose right_pose \
  --threshold-cm "$split_cm" --rotation-deg "$split_deg" \
  --output "$npz_dir" > "$check_dir/trans_summary.json" || trans_status=$?
if [[ -f "$npz_dir/trans_report.json" ]]; then
  mv -- "$npz_dir/trans_report.json" "$check_dir/trans_report.json"
fi
converted=("$npz_dir"/*.npz)
if [[ ${#converted[@]} -eq 0 || $trans_status -ne 0 && $trans_status -ne 2 ]]; then
  echo "No usable converted trajectories; see $check_dir/trans_summary.json" >&2
  exit 2
fi

if [[ -f "$library" ]]; then
  echo "[3/3] Build library: reuse $library"
else
  echo "[3/3] Build library: ${SAMPLES:-200000} samples -> $library"
  mkdir -p -- "$(dirname -- "$library")"
  "$python_bin" -m omnik.omni_ik build \
    --robot "$robot_config" --output "$library" \
    --samples "${SAMPLES:-200000}" --seed 0 > "$check_dir/build_library.json"
fi
echo "[3/3] Search: ${solve_hz} Hz, ${position_cm} cm / ${orientation_deg} degrees"
search_status=0
"$python_bin" -m omnik.omni_ik search \
  --robot "$robot_config" --input "$npz_dir" --library "$library" \
  --output "$joints_dir" --fps "$solve_hz" \
  --top-k "${TOP_K:-2}" --candidates "${CANDIDATES:-4}" \
  --retrieval-count "${RETRIEVAL_COUNT:-4}" --beam-width "${BEAM_WIDTH:-8}" \
  --position-tolerance "$position_tolerance" \
  --orientation-tolerance-deg "$orientation_deg" \
  --nodes "${NODES:-1}" > "$check_dir/search_run.json" || search_status=$?
"$python_bin" - "$check_dir/search_run.json" <<'PY'
import json
import sys
from pathlib import Path
report = json.loads(Path(sys.argv[1]).read_text())
outputs = report.get("outputs") or []
failures = report.get("failures") or []
print(f"Saved {len(outputs)} joint trajectories; {len(failures)} search failures")
PY
echo "Check reports: $check_dir"
echo "EEF trajectories: $npz_dir"
echo "Joint trajectories: $joints_dir"
echo "Library: $library"
exit "$search_status"
