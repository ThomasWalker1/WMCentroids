#!/usr/bin/env bash
# Train all point_maze (umaze) straightening variants sequentially on a single GPU.
#
# Variants trained:
#   baseline      – no straightening
#   cos           – cosine curvature on predictor output embeddings z_pred
#   centcos_all   – cosine curvature on unit-normalised Jacobian centroids, all FFN layers
#   centcos_goal  – align per-layer centroid direction with (z_tgt - z_src) goal direction
#   centcos_cross – enforce directional agreement between consecutive-layer centroids
#   centcos_norm  – centcos_all + centroid-norm consistency (constant-speed trajectories)
#
# Usage:
#   export DATASET_DIR=/path/to/data
#   bash train_point_maze.sh
#
# Optional overrides (env vars):
#   SCALE   straightening loss coefficient (default: 1e-1)
#   GPU     GPU id                         (default: 0)
#   USE_HDF5  set to true if HDF5 dataset exists (auto-detected if omitted)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCALE="${SCALE:-1e-1}"
GPU="${GPU:-0}"
USE_FRAME_FILES="${USE_FRAME_FILES:-false}"

if [[ -z "${DATASET_DIR:-}" ]]; then
    echo "ERROR: DATASET_DIR is not set.  export DATASET_DIR=/path/to/data"
    exit 1
fi

if [[ -z "${USE_HDF5:-}" ]]; then
    HDF5_PATH="${DATASET_DIR}/point_maze/obses/obses.h5"
    USE_HDF5=false
    [[ -f "${HDF5_PATH}" ]] && USE_HDF5=true && echo "Auto-detected HDF5 dataset: ${HDF5_PATH}"
fi

mkdir -p "${SCRIPT_DIR}/logs"
cd "${SCRIPT_DIR}"

echo "Training umaze variants on GPU ${GPU} (SCALE=${SCALE})..."
echo ""

run_variant() {
    local name="$1"
    local straighten="$2"
    local logfile="${SCRIPT_DIR}/logs/train_${name}.log"
    echo "==> ${name} (straighten=${straighten})"
    PYTHON="${PYTHON:-python3}"
    CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" train.py \
        --config-name train.yaml \
        env=point_maze \
        training.straighten="${straighten}" \
        env.dataset.use_frame_files="${USE_FRAME_FILES}" \
        env.dataset.use_hdf5="${USE_HDF5}" \
        > "${logfile}" 2>&1
    echo "    Done. Log: ${logfile}"
}

E0=0; run_variant baseline       False                   || E0=$?
E1=0; run_variant cos            "cos${SCALE}"           || E1=$?
E2=0; run_variant centcos_all    "centcos_all${SCALE}"   || E2=$?
E3=0; run_variant centcos_goal   "centcos_goal${SCALE}"  || E3=$?
E4=0; run_variant centcos_cross  "centcos_cross${SCALE}" || E4=$?
E5=0; run_variant centcos_norm   "centcos_norm${SCALE}"  || E5=$?

echo ""
echo "Results:"
echo "  baseline     : $([ "${E0}" -eq 0 ] && echo OK || echo "FAILED (exit ${E0})")"
echo "  cos          : $([ "${E1}" -eq 0 ] && echo OK || echo "FAILED (exit ${E1})")"
echo "  centcos_all  : $([ "${E2}" -eq 0 ] && echo OK || echo "FAILED (exit ${E2})")"
echo "  centcos_goal : $([ "${E3}" -eq 0 ] && echo OK || echo "FAILED (exit ${E3})")"
echo "  centcos_cross: $([ "${E4}" -eq 0 ] && echo OK || echo "FAILED (exit ${E4})")"
echo "  centcos_norm : $([ "${E5}" -eq 0 ] && echo OK || echo "FAILED (exit ${E5})")"

[[ "${E0}" -eq 0 && "${E1}" -eq 0 && "${E2}" -eq 0 && \
   "${E3}" -eq 0 && "${E4}" -eq 0 && "${E5}" -eq 0 ]]
