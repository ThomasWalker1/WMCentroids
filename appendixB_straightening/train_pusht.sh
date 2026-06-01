#!/usr/bin/env bash
# train_pusht.sh
#
# Train the three reported variants (baseline, cos, centcos) on PushT.
# Replicates the point_maze experiment on the push-T contact manipulation task
# to validate that the output-space / Jacobian-space geometry decoupling
# finding generalises beyond Point Maze.
#
# Usage:
#   export DATASET_DIR=/path/to/data
#   bash train_pusht.sh
#
# Optional overrides:
#   GPU         GPU id          (default: 0)
#   SCALE       loss scale      (default: 1e-1)
#   CKPT_ROOT   checkpoint dir  (default: checkpoints/pusht)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU="${GPU:-0}"
SCALE="${SCALE:-1e-1}"
CKPT_ROOT="${CKPT_ROOT:-${SCRIPT_DIR}/checkpoints/pusht}"
PYTHON="${PYTHON:-python3}"

if [[ -z "${DATASET_DIR:-}" ]]; then
    echo "ERROR: DATASET_DIR is not set.  export DATASET_DIR=/path/to/data"
    exit 1
fi

mkdir -p "${CKPT_ROOT}"

train_variant() {
    local VARIANT="$1"
    local STRAIGHTEN="$2"
    echo "================================================================"
    echo "Training: ${VARIANT}  (straighten=${STRAIGHTEN})"
    echo "================================================================"
    CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" train.py \
        --config-name train.yaml \
        env=pusht \
        "training.straighten=${STRAIGHTEN}" \
        "training.output_dir=${CKPT_ROOT}" \
        2>&1 | tee "${SCRIPT_DIR}/logs/train_pusht_${VARIANT}.log"
    echo ""
}

mkdir -p "${SCRIPT_DIR}/logs"

train_variant "baseline" "False"
train_variant "cos"      "cos${SCALE}"
train_variant "centcos"  "centcos_all${SCALE}"

echo "All PushT training runs complete. Checkpoints in ${CKPT_ROOT}"
echo "Next: run eval_pusht.sh to evaluate geometry and planning SR."
