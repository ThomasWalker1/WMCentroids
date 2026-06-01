#!/usr/bin/env bash
# Evaluate all point_maze (umaze) straightening variants.
#
# Runs three offline evaluations for each checkpoint:
#   1. Centroid autocorrelation along trajectories
#   2. Oracle-context predictor MSE to goal (pred_out, centroid, FFN-inp spaces)
#   3. Autoregressive rollout MSE to goal
#
# Usage:
#   export DATASET_DIR=/path/to/data
#   bash eval_point_maze.sh
#
# Optional overrides (env vars):
#   CKPT_ROOT   directory containing run dirs  (default: checkpoints/test)
#   GPU         GPU id                         (default: 0)
#   N_EPISODES  episodes per eval              (default: 5)
#   EPOCH       checkpoint epoch               (default: latest)
#   SCALE       scale used during training     (default: 1e-1)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU="${GPU:-0}"
N_EPISODES="${N_EPISODES:-20}"
EPOCH="${EPOCH:-}"
SCALE="${SCALE:-1e-1}"
CKPT_ROOT="${CKPT_ROOT:-${SCRIPT_DIR}/checkpoints/test}"

if [[ -z "${DATASET_DIR:-}" ]]; then
    echo "ERROR: DATASET_DIR is not set.  export DATASET_DIR=/path/to/data"
    exit 1
fi

find_run() {
    local pattern="$1"
    local match
    match="$(find "${CKPT_ROOT}" -maxdepth 1 -type d -name "*${pattern}*" | head -n1)"
    if [[ -z "${match}" ]]; then
        echo "ERROR: no run dir matching '*${pattern}*' under ${CKPT_ROOT}" >&2
        exit 1
    fi
    echo "${match}"
}

# Only evaluate the three reported variants.
CKPT_BASELINE="$(find_run "False")"
CKPT_COS="$(find_run "_cos${SCALE}_")"
CKPT_CENTCOS="$(find_run "e_centcos_all${SCALE}")"

echo "Checkpoints:"
echo "  baseline : ${CKPT_BASELINE}"
echo "  cos      : ${CKPT_COS}"
echo "  centcos  : ${CKPT_CENTCOS}"
echo ""

CKPTS="${CKPT_BASELINE} ${CKPT_COS} ${CKPT_CENTCOS}"

mkdir -p "${SCRIPT_DIR}/logs"
EPOCH_FLAG=""
[[ -n "${EPOCH}" ]] && EPOCH_FLAG="--epoch ${EPOCH}"

cd "${SCRIPT_DIR}"

PYTHON="${PYTHON:-python3}"

run_eval() {
    local script="$1" log="$2" out="$3"
    echo "==> ${script} ..."
    CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" "${script}" \
        --checkpoints ${CKPTS} \
        --dataset-path "${DATASET_DIR}/point_maze" \
        --n-episodes "${N_EPISODES}" \
        ${EPOCH_FLAG} \
        --output "${out}" \
        2>&1 | tee "${log}"
    echo "    Done. JSON: ${out}"
    echo ""
}

run_eval eval_centroid_autocorr.py \
    "${SCRIPT_DIR}/logs/autocorr.log" \
    "${SCRIPT_DIR}/logs/autocorr.json"

run_eval eval_predictor_mse.py \
    "${SCRIPT_DIR}/logs/predictor_mse.log" \
    "${SCRIPT_DIR}/logs/predictor_mse.json"

run_eval eval_rollout_mse.py \
    "${SCRIPT_DIR}/logs/rollout_mse.log" \
    "${SCRIPT_DIR}/logs/rollout_mse.json"

run_eval eval_curvature.py \
    "${SCRIPT_DIR}/logs/curvature.log" \
    "${SCRIPT_DIR}/logs/curvature.json"

run_eval eval_noise_robustness.py \
    "${SCRIPT_DIR}/logs/noise_robustness.log" \
    "${SCRIPT_DIR}/logs/noise_robustness.json"

echo "All evaluations complete. Results in ${SCRIPT_DIR}/logs/"

# ---------------------------------------------------------------------------
# Planning success rate — requires the point_maze environment to be available
# ---------------------------------------------------------------------------
echo ""
echo "==> plan.py (GD, point_maze) ..."
for VARIANT in baseline cos centcos; do
    case "$VARIANT" in
        baseline) CKPT_DIR="${CKPT_BASELINE}" ;;
        cos)      CKPT_DIR="${CKPT_COS}" ;;
        centcos)  CKPT_DIR="${CKPT_CENTCOS}" ;;
    esac
    LOG_FILE="${SCRIPT_DIR}/logs/plan_gd_${VARIANT}.log"
    echo "  [${VARIANT}] -> ${LOG_FILE}"
    CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" plan.py \
        --config-name plan_gd.yaml \
        ckpt_base_path="${CKPT_DIR}" \
        model_name="${VARIANT}" \
        2>&1 | tee "${LOG_FILE}" || echo "  [WARN] plan.py failed for ${VARIANT}"
done
echo "Planning evaluation complete."
