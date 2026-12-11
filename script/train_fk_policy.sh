#!/usr/bin/env bash
set -euo pipefail

FK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 1 ]]; then
  echo "Usage: bash script/train_fk_policy.sh DATASET_DIR [ROBOT_JSON] [train options]" >&2
  echo "Single GPU: FK_DEVICE=cuda:0; multiple GPUs: FK_GPUS=0,1" >&2
  echo "Robot defaults to config.robot_config; FK_CONFIG selects the training JSON" >&2
  exit 2
fi
FK_DATASET="$1"
shift
FK_ROBOT_ARGS=()
if [[ $# -gt 0 && "$1" != --* ]]; then
  FK_ROBOT_ARGS=(--robot-config "$1")
  shift
fi
FK_RUN="${FK_RUN_DIR:-$FK_DATASET/fk_policy/flashsac}"
FK_EXECUTABLE="${FK_PYTHON:-$FK_ROOT/.venv/bin/python}"
FK_CONFIG_PATH="${FK_CONFIG:-$FK_ROOT/src/omnik/omni_ik/fk_policy/flashsac.json}"
# Keep caller-relative dataset, config and robot paths consistent with the CLI.
export PYTHONPATH="$FK_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
FK_LAUNCH=(-m omnik.omni_ik.fk_policy)
FK_SELECTED_DEVICE="${FK_DEVICE:-cuda:0}"
if [[ ${FK_GPUS+x} ]]; then
  if [[ ! "$FK_GPUS" =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]]; then
    echo "FK_GPUS must contain comma-separated CUDA indices, e.g. 0,1" >&2
    exit 2
  fi
  if [[ ! "${FK_DEVICE:-cuda}" =~ ^cuda(:[0-9]+)?$ ]]; then
    echo "FK_GPUS requires CUDA; remove the conflicting FK_DEVICE setting" >&2
    exit 2
  fi
  IFS=',' read -r -a FK_GPU_IDS <<< "$FK_GPUS"
  FK_SEEN_GPUS=","
  for FK_GPU_ID in "${FK_GPU_IDS[@]}"; do
    if [[ "$FK_SEEN_GPUS" == *",$FK_GPU_ID,"* ]]; then
      echo "FK_GPUS contains duplicate CUDA index: $FK_GPU_ID" >&2
      exit 2
    fi
    FK_SEEN_GPUS+="$FK_GPU_ID,"
  done
  export CUDA_VISIBLE_DEVICES="$FK_GPUS"
  FK_SELECTED_DEVICE=cuda
  FK_LAUNCH=(-m torch.distributed.run --standalone --nnodes=1
    "--nproc-per-node=${#FK_GPU_IDS[@]}" --module omnik.omni_ik.fk_policy)
fi
exec "$FK_EXECUTABLE" "${FK_LAUNCH[@]}" train \
  --input "$FK_DATASET" ${FK_ROBOT_ARGS[@]+"${FK_ROBOT_ARGS[@]}"} --run-dir "$FK_RUN" \
  --config "$FK_CONFIG_PATH" \
  --device "$FK_SELECTED_DEVICE" "$@"
