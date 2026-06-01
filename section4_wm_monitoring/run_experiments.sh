#!/usr/bin/env bash
# run_experiments.sh
#
# Runs the full centroid experiment pipeline for one or both tasks.
# Each eval job takes ~4 hours on a single A6000; 7 jobs run in parallel
# across GPUs 0-6.  The feature dictionary build (~20 min) must finish
# before evals start, so it runs synchronously on GPU 0.
#
# Usage:
#   ./run_experiments.sh [pusht|tworoom|both]   (default: both)
#
# Requirements:
#   - nvidia-smi shows at least 7 free GPUs
#   - STABLEWM_HOME set or defaults to ~/.stable-wm
#   - Run from WMCentroids/section4_wm_monitoring/

set -euo pipefail

TASK="${1:-both}"
PYTHON="${PYTHON:-python3}"
STABLEWM_HOME="${STABLEWM_HOME:-${HOME}/.stable-wm}"
export STABLEWM_HOME MUJOCO_GL=osmesa

if [[ "$TASK" != "pusht" && "$TASK" != "tworoom" && "$TASK" != "both" ]]; then
    echo "Usage: $0 [pusht|tworoom|both]" >&2
    exit 1
fi

run_task() {
    local TASK_NAME="$1"   # pusht or tworoom
    local GPU_OFFSET="$2"  # first GPU index to use (0 or 7 when both tasks run sequentially)

    # -----------------------------------------------------------------------
    # Task-specific settings
    # -----------------------------------------------------------------------
    if [[ "$TASK_NAME" == "pusht" ]]; then
        local POLICY="pusht/lewm"
        local DATASET="pusht_expert_train"
        local DICT_OUT="pusht/feature_dicts.pt"
        local CONFIG="pusht"
        local OUT_DIR="$STABLEWM_HOME/pusht/gap_exp"
        local ANALYSE="$PYTHON $(dirname "$0")/analyse_gap_results.py"
    else
        local POLICY="tworoom/lewm"
        local DATASET="tworoom"
        local DICT_OUT="tworoom/feature_dicts.pt"
        local CONFIG="tworoom"
        local OUT_DIR="$STABLEWM_HOME/tworoom/gap_exp"
        local ANALYSE="$PYTHON $(dirname "$0")/analyse_gap_tworoom.py"
    fi

    mkdir -p "$OUT_DIR"

    # -----------------------------------------------------------------------
    # Step 1: Feature dictionary (synchronous — evals depend on it)
    # -----------------------------------------------------------------------
    local DICT_PATH="$STABLEWM_HOME/$DICT_OUT"
    if [[ -f "$DICT_PATH" ]]; then
        echo "[$TASK_NAME] Feature dictionary already exists at $DICT_PATH — skipping build."
    else
        echo "[$TASK_NAME] Building feature dictionary on GPU $GPU_OFFSET ..."
        CUDA_VISIBLE_DEVICES=$GPU_OFFSET "$PYTHON" build_feature_dictionary.py \
            --policy "$POLICY" \
            --dataset "$DATASET" \
            --n-train 2000 --n-atoms 64 --n-components 64 \
            --batch-size 8 --seed 42 --device cuda \
            --output "$DICT_OUT"
        echo "[$TASK_NAME] Feature dictionary built."
    fi

    # -----------------------------------------------------------------------
    # Step 2: Launch 7 eval jobs in parallel across GPUs GPU_OFFSET+{0..6}
    # -----------------------------------------------------------------------
    echo "[$TASK_NAME] Launching eval jobs..."
    local PIDS=()

    # In-distribution: seeds 40-44 (2 receding steps)
    for i in 0 1 2 3 4; do
        local SEED=$((40 + i))
        local GPU=$((GPU_OFFSET + i))
        local OUT_FILE="${TASK_NAME}/gap_exp/indist_s${SEED}.txt"
        if [[ -f "$STABLEWM_HOME/$OUT_FILE" ]]; then
            echo "[$TASK_NAME] seed=$SEED in-dist already done — skipping."
        else
            CUDA_VISIBLE_DEVICES=$GPU "$PYTHON" eval_feature_dict.py \
                --config-name="$CONFIG" \
                policy="$POLICY" solver=cem \
                seed="$SEED" \
                "eval.goal_offset_steps=25" \
                "eval.eval_budget=50" \
                "output.filename=$OUT_FILE" \
                > "$OUT_DIR/indist_s${SEED}.run.log" 2>&1 &
            PIDS+=($!)
            echo "[$TASK_NAME] seed=$SEED in-dist on GPU $GPU (PID ${PIDS[-1]})"
        fi
    done

    # OOD: offset=75, budget=100 (4 receding steps)
    local OOD_FILE="${TASK_NAME}/gap_exp/ood_clean_s42.txt"
    if [[ -f "$STABLEWM_HOME/$OOD_FILE" ]]; then
        echo "[$TASK_NAME] OOD already done — skipping."
    else
        local GPU=$((GPU_OFFSET + 5))
        CUDA_VISIBLE_DEVICES=$GPU "$PYTHON" eval_feature_dict.py \
            --config-name="$CONFIG" \
            policy="$POLICY" solver=cem \
            seed=42 \
            "eval.goal_offset_steps=75" \
            "eval.eval_budget=100" \
            "output.filename=$OOD_FILE" \
            > "$OUT_DIR/ood_clean_s42.run.log" 2>&1 &
        PIDS+=($!)
        echo "[$TASK_NAME] OOD on GPU $((GPU_OFFSET+5)) (PID ${PIDS[-1]})"
    fi

    # Extended budget: offset=25, budget=100 (adaptive replanning analysis)
    local B100_FILE="${TASK_NAME}/gap_exp/indist_s42_budget100.txt"
    if [[ -f "$STABLEWM_HOME/$B100_FILE" ]]; then
        echo "[$TASK_NAME] budget=100 already done — skipping."
    else
        local GPU=$((GPU_OFFSET + 6))
        CUDA_VISIBLE_DEVICES=$GPU "$PYTHON" eval_feature_dict.py \
            --config-name="$CONFIG" \
            policy="$POLICY" solver=cem \
            seed=42 \
            "eval.goal_offset_steps=25" \
            "eval.eval_budget=100" \
            "output.filename=$B100_FILE" \
            > "$OUT_DIR/indist_s42_budget100.run.log" 2>&1 &
        PIDS+=($!)
        echo "[$TASK_NAME] budget=100 on GPU $((GPU_OFFSET+6)) (PID ${PIDS[-1]})"
    fi

    # -----------------------------------------------------------------------
    # Step 3: Wait for all jobs, then aggregate
    # -----------------------------------------------------------------------
    if [[ ${#PIDS[@]} -gt 0 ]]; then
        echo "[$TASK_NAME] Waiting for ${#PIDS[@]} jobs..."
        local FAILED=0
        for PID in "${PIDS[@]}"; do
            if ! wait "$PID"; then
                echo "[$TASK_NAME] WARNING: job PID=$PID exited with error." >&2
                FAILED=$((FAILED + 1))
            fi
        done
        if [[ $FAILED -gt 0 ]]; then
            echo "[$TASK_NAME] $FAILED job(s) failed. Check *.run.log files in $OUT_DIR." >&2
            return 1
        fi
    fi

    # -----------------------------------------------------------------------
    # Step 2b: OOD multi-seed (seeds 40, 41, 43, 44) — runs after step 2 GPUs free
    # -----------------------------------------------------------------------
    local OOD_PIDS=()
    local OOD_SEEDS=(40 41 43 44)
    for i in "${!OOD_SEEDS[@]}"; do
        local SEED="${OOD_SEEDS[$i]}"
        local GPU=$((GPU_OFFSET + i % 4))
        local OOD_FILE="${TASK_NAME}/gap_exp/ood_clean_s${SEED}.txt"
        if [[ -f "$STABLEWM_HOME/$OOD_FILE" ]]; then
            echo "[$TASK_NAME] OOD seed=$SEED already done — skipping."
        else
            CUDA_VISIBLE_DEVICES=$GPU "$PYTHON" eval_feature_dict.py \
                --config-name="$CONFIG" \
                policy="$POLICY" solver=cem \
                seed="$SEED" \
                "eval.goal_offset_steps=75" \
                "eval.eval_budget=100" \
                "output.filename=$OOD_FILE" \
                > "$OUT_DIR/ood_clean_s${SEED}.run.log" 2>&1 &
            OOD_PIDS+=($!)
            echo "[$TASK_NAME] OOD seed=$SEED on GPU $GPU (PID ${OOD_PIDS[-1]})"
        fi
    done
    if [[ ${#OOD_PIDS[@]} -gt 0 ]]; then
        echo "[$TASK_NAME] Waiting for ${#OOD_PIDS[@]} OOD multi-seed jobs..."
        local OOD_FAILED=0
        for PID in "${OOD_PIDS[@]}"; do
            if ! wait "$PID"; then
                echo "[$TASK_NAME] WARNING: OOD job PID=$PID exited with error." >&2
                OOD_FAILED=$((OOD_FAILED + 1))
            fi
        done
        if [[ $OOD_FAILED -gt 0 ]]; then
            echo "[$TASK_NAME] $OOD_FAILED OOD job(s) failed." >&2
        fi
    fi

    echo "[$TASK_NAME] All jobs done. Running analysis..."
    STABLEWM_HOME="$STABLEWM_HOME" $ANALYSE
    echo "[$TASK_NAME] Done."
}

# -----------------------------------------------------------------------
# Top-level dispatch
# -----------------------------------------------------------------------
# When running both tasks, PushT uses GPUs 0-6 and TwoRoom uses 0-6
# sequentially (PushT finishes first, then TwoRoom reuses the same GPUs).
# If you have 14+ GPUs, edit GPU_OFFSET below to run them in parallel.
# -----------------------------------------------------------------------

if [[ "$TASK" == "pusht" ]]; then
    run_task pusht 0
elif [[ "$TASK" == "tworoom" ]]; then
    run_task tworoom 0
else
    echo "Running PushT first, then TwoRoom (sequential, 7 GPUs each)."
    run_task pusht 0
    run_task tworoom 0
fi
