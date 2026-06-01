#!/usr/bin/env bash
# run_rand_proj_ablation.sh
#
# W2 ablation: replace LCH centroids (Jacobian row-sums) with random
# Gaussian projections of the same MLP-block inputs, then re-run the full
# failure-prediction evaluation pipeline.
#
# Step 1: Build random-projection feature dictionaries for both tasks (~10 min each).
# Step 2: Run 5-seed OOD evaluations with the RP variant (~34 min each).
# Step 3: Run analysis comparing RP AUC vs true centroid AUC.
#
# Usage:
#   ./run_rand_proj_ablation.sh [pusht|tworoom|both]   (default: both)
#
# Requirements:
#   - STABLEWM_HOME set or defaults to ~/.stable-wm
#   - Original feature_dicts.pt already built (run run_experiments.sh first)
#   - ≥5 free GPUs (GPUs 0-4 used for seeds 40-44 in parallel)

set -euo pipefail

TASK="${1:-both}"
PYTHON="${PYTHON:-python3}"
STABLEWM_HOME="${STABLEWM_HOME:-${HOME}/.stable-wm}"
export STABLEWM_HOME MUJOCO_GL=osmesa
RP_SEED=42   # seed for random projection matrices

run_ablation() {
    local TASK_NAME="$1"
    local GPU_OFFSET="$2"

    if [[ "$TASK_NAME" == "pusht" ]]; then
        local POLICY="pusht/lewm"
        local DATASET="pusht_expert_train"
        local CONFIG="pusht"
        local OUT_DIR="$STABLEWM_HOME/pusht/gap_exp"
    else
        local POLICY="tworoom/lewm"
        local DATASET="tworoom"
        local CONFIG="tworoom"
        local OUT_DIR="$STABLEWM_HOME/tworoom/gap_exp"
    fi

    mkdir -p "$OUT_DIR"

    # -----------------------------------------------------------------------
    # Step 1: Build random-projection feature dictionary
    # -----------------------------------------------------------------------
    local RP_DICT="$STABLEWM_HOME/${TASK_NAME}/feature_dicts_rp.pt"
    if [[ -f "$RP_DICT" ]]; then
        echo "[$TASK_NAME] RP feature dict already exists — skipping build."
    else
        echo "[$TASK_NAME] Building RP feature dictionary on GPU $GPU_OFFSET ..."
        CUDA_VISIBLE_DEVICES=$GPU_OFFSET "$PYTHON" build_feature_dictionary.py \
            --policy "$POLICY" \
            --dataset "$DATASET" \
            --n-train 2000 --n-atoms 64 --n-components 64 \
            --batch-size 8 --seed 42 --device cuda \
            --use-random-projection --rp-seed "$RP_SEED" \
            --output "${TASK_NAME}/feature_dicts.pt"   # auto-renamed to feature_dicts_rp.pt
        echo "[$TASK_NAME] RP feature dictionary built."
    fi

    # -----------------------------------------------------------------------
    # Step 2: 5-seed OOD evaluations with RP centroids
    # -----------------------------------------------------------------------
    echo "[$TASK_NAME] Launching 5-seed RP OOD evaluations..."
    local PIDS=()
    for i in 0 1 2 3 4; do
        local SEED=$((40 + i))
        local GPU=$((GPU_OFFSET + i))
        local OUT_FILE="${TASK_NAME}/gap_exp/ood_rp_s${SEED}.txt"

        if [[ -f "$STABLEWM_HOME/$OUT_FILE" ]]; then
            echo "[$TASK_NAME] seed=$SEED RP OOD already done — skipping."
            continue
        fi

        CUDA_VISIBLE_DEVICES=$GPU "$PYTHON" eval_feature_dict.py \
            --config-name="$CONFIG" \
            policy="$POLICY" solver=cem \
            seed="$SEED" \
            "eval.goal_offset_steps=75" \
            "eval.eval_budget=100" \
            "+rp_seed=$RP_SEED" \
            "output.filename=$OUT_FILE" \
            > "$OUT_DIR/ood_rp_s${SEED}.run.log" 2>&1 &
        PIDS+=($!)
        echo "[$TASK_NAME] seed=$SEED RP OOD on GPU $GPU (PID ${PIDS[-1]})"
    done

    if [[ ${#PIDS[@]} -gt 0 ]]; then
        echo "[$TASK_NAME] Waiting for ${#PIDS[@]} RP OOD jobs..."
        local FAILED=0
        for PID in "${PIDS[@]}"; do
            if ! wait "$PID"; then
                echo "[$TASK_NAME] WARNING: job PID=$PID exited with error." >&2
                FAILED=$((FAILED + 1))
            fi
        done
        [[ $FAILED -gt 0 ]] && echo "[$TASK_NAME] $FAILED job(s) failed." >&2
    fi

    echo "[$TASK_NAME] RP OOD evaluations complete."
}

if [[ "$TASK" == "pusht" ]]; then
    run_ablation pusht 0
elif [[ "$TASK" == "tworoom" ]]; then
    run_ablation tworoom 0
else
    echo "Running Push-T first (GPUs 0-4), then TwoRoom (GPUs 0-4)."
    run_ablation pusht 0
    run_ablation tworoom 0
fi

echo ""
echo "Ablation runs complete.  Run:"
echo "  STABLEWM_HOME=$STABLEWM_HOME python analyse_rand_proj_ablation.py"
echo "to compare centroid AUC vs random-projection AUC across seeds."
