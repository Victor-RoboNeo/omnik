#!/usr/bin/env bash
# Usage: bash script/process_data.sh DATASET_DIR [ROBOT_JSON]
# DATASET_DIR contains *.h5, or contains a data_h5/ folder.
# Optional environment settings: PYTHON, THRESHOLD_CM, CHECK_ROTATION_DEG,
# SPLIT_CM, SPLIT_DEG, SEARCH_CM, SEARCH_DEG, ATTEMPTS_PER_FRAME, CANDIDATES, NODES.
# Trans splits each relative step for the 60 Hz stage. A 30 Hz frame stacks
# two of those pieces, so its commanded delta stays within twice the split,
# plus 1 degree. build2 searches only 1 cm / 2 degrees around that true delta
# and keeps the trajectory with the smallest tracking error.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: bash $0 DATASET_DIR [ROBOT_JSON]" >&2
  exit 2
fi
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
dataset_dir="$(realpath -e -- "$1")"
python_bin="${PYTHON:-$project_dir/.venv/bin/python}"
robot_config="$(realpath -e -- "${2:-$project_dir/src/omnik/ik_gen/examples/bi_home.json}")"
raw_dir="$dataset_dir"
[[ ! -d "$dataset_dir/data_h5" ]] || raw_dir="$dataset_dir/data_h5"
check_dir="$dataset_dir/check"
joints_dir="$dataset_dir/joints"
npz_dir="$check_dir/npz"
build_dir="$check_dir/build2"
# Check only reports raw H5 jumps. It does not edit them.
check_rotation_deg="${CHECK_ROTATION_DEG:-6}"
# 60 Hz pieces are one trans step. Two pieces fit in one 30 Hz frame, so the
# commanded delta is at most twice the split, with one extra degree.
split_hz=60
solve_hz=30
split_cm="${SPLIT_CM:-2}"
split_deg="${SPLIT_DEG:-3}"
frame_scale="$(awk -v split_hz="$split_hz" -v solve_hz="$solve_hz" 'BEGIN { printf "%.6f", split_hz / solve_hz }')"
frame_delta_cm="$(awk -v cm="$split_cm" -v scale="$frame_scale" 'BEGIN { printf "%.6g", scale * cm }')"
frame_delta_deg="$(awk -v deg="$split_deg" -v scale="$frame_scale" 'BEGIN { printf "%.6g", scale * deg + 1 }')"
# Nearby search and the largest miss that may still be kept. The exact target
# is tried first; a kept path is the one with the smallest tracking error.
search_cm="${SEARCH_CM:-1}"
search_deg="${SEARCH_DEG:-2}"
position_tolerance="$(awk -v cm="$search_cm" 'BEGIN { printf "%.6f", cm / 100 }')"
orientation_deg="$(awk -v deg="$search_deg" 'BEGIN { printf "%.6f", deg }')"
cd -- "$project_dir"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

shopt -s nullglob
raw_files=("$raw_dir"/*.h5)
if [[ ${#raw_files[@]} -eq 0 ]]; then
  echo "No top-level H5 files in $raw_dir" >&2
  exit 2
fi
# Do not mix old trajectories with the current conversion.
for directory in "$npz_dir" "$joints_dir" "$build_dir/joints" "$build_dir/libraries"; do
  existing=("$directory"/*.npz)
  if [[ ${#existing[@]} -gt 0 ]]; then
    echo "Output already contains NPZ files: $directory. Move the previous outputs before rerunning." >&2
    exit 2
  fi
done
mkdir -p -- "$check_dir" "$npz_dir" "$joints_dir"
work_dir="$(mktemp -d /tmp/omnik-process-data.XXXXXX)"
trap 'rm -rf -- "$work_dir"' EXIT
mkdir -- "$work_dir/raw"
# Snapshot only source H5 names, so generated folders never enter a later check.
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
# Keep the original dataset path in the persistent check report.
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

echo "[3/3] Build2: ${solve_hz} Hz, frame delta <= ${frame_delta_cm} cm / ${frame_delta_deg} degrees, search ${search_cm} cm / ${search_deg} degrees"
build_status=0
# ik_gen trans already applies the Pico-to-tool basis transform.
# Use robot here to avoid applying that transform a second time.
# build2 creates joints/ and libraries/ beneath its output root; publish its
# successful joint NPZ directly into DATASET_DIR/joints after completion.
"$python_bin" -m omnik.omni_ik build2 \
  --robot "$robot_config" --input "$npz_dir" --input-basis robot \
  --output "$build_dir" --fps "$solve_hz" \
  --attempts-per-frame "${ATTEMPTS_PER_FRAME:-8}" \
  --candidates "${CANDIDATES:-8}" --top-k 4 --beam-width 32 \
  --position-tolerance "$position_tolerance" \
  --orientation-tolerance-deg "$orientation_deg" \
  --position-radius "$position_tolerance" \
  --orientation-radius-deg "$orientation_deg" \
  --nodes "${NODES:-16}" --seed 0 > "$check_dir/build2_run.json" || build_status=$?
"$python_bin" - "$build_dir/summary.json" "$joints_dir" "$check_dir/build2_run.json" <<'PY'
import json
import shutil
import sys
from pathlib import Path
report_path, output_dir, run_report = map(Path, sys.argv[1:])
report = json.loads(report_path.read_text())
if report['status'] not in ('completed', 'completed_with_failures'):
    raise RuntimeError('build2 did not complete; see its report')
for entry in report['outputs']:
    source = Path(entry['output'])
    target = output_dir / source.name
    if target.exists():
        raise FileExistsError(target)
    shutil.move(source, target)
    entry['output'] = str(target)
text = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
report_path.write_text(text)
run_report.write_text(text)
print(f"Saved {len(report['outputs'])} joint trajectories; {len(report['failures'])} build2 failures")
PY
echo "Check reports: $check_dir"
echo "EEF trajectories: $npz_dir"
echo "Joint trajectories: $joints_dir"
exit "$build_status"
