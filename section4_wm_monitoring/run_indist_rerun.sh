#!/usr/bin/env bash
# run_indist_rerun.sh
#
# Re-runs in-distribution evaluations for W5 (c_act / E5b) and W9
# (probe learning curve), writing to *_v2.txt / *_v2.log.json so the
# original results are not overwritten.
#
# Runs 5 seeds in parallel, Push-T on GPUs 0-4, TwoRoom on GPUs 0-4
# (sequentially after Push-T).
#
# Usage:
#   ./run_indist_rerun.sh [pusht|tworoom|both]   (default: both)
#
# Requirements:
#   - STABLEWM_HOME set or defaults to ~/.stable-wm
#   - Feature dicts already exist (run run_experiments.sh first if not)

set -euo pipefail

TASK="${1:-both}"
PYTHON="${PYTHON:-python3}"
STABLEWM_HOME="${STABLEWM_HOME:-${HOME}/.stable-wm}"
export STABLEWM_HOME MUJOCO_GL=osmesa

rerun_task() {
    local TASK_NAME="$1"
    local GPU_OFFSET="$2"

    if [[ "$TASK_NAME" == "pusht" ]]; then
        local POLICY="pusht/lewm"
        local CONFIG="pusht"
        local OUT_DIR="$STABLEWM_HOME/pusht/gap_exp"
    else
        local POLICY="tworoom/lewm"
        local CONFIG="tworoom"
        local OUT_DIR="$STABLEWM_HOME/tworoom/gap_exp"
    fi

    mkdir -p "$OUT_DIR"
    local PIDS=()

    for i in 0 1 2 3 4; do
        local SEED=$((40 + i))
        local GPU=$((GPU_OFFSET + i))
        local OUT_FILE="${TASK_NAME}/gap_exp/indist_s${SEED}_v2.txt"

        if [[ -f "$STABLEWM_HOME/$OUT_FILE" ]]; then
            echo "[$TASK_NAME] seed=$SEED v2 already done — skipping."
            continue
        fi

        echo "[$TASK_NAME] Launching seed=$SEED on GPU $GPU (output: $OUT_FILE)"
        CUDA_VISIBLE_DEVICES=$GPU "$PYTHON" eval_feature_dict.py \
            --config-name="$CONFIG" \
            policy="$POLICY" solver=cem \
            seed="$SEED" \
            "eval.goal_offset_steps=25" \
            "eval.eval_budget=50" \
            "output.filename=$OUT_FILE" \
            > "$OUT_DIR/indist_s${SEED}_v2.run.log" 2>&1 &
        PIDS+=($!)
        echo "[$TASK_NAME] seed=$SEED PID=${PIDS[-1]}"
    done

    if [[ ${#PIDS[@]} -eq 0 ]]; then
        echo "[$TASK_NAME] All seeds already done."
        return 0
    fi

    echo "[$TASK_NAME] Waiting for ${#PIDS[@]} jobs..."
    local FAILED=0
    for PID in "${PIDS[@]}"; do
        if ! wait "$PID"; then
            echo "[$TASK_NAME] WARNING: job PID=$PID exited with error." >&2
            FAILED=$((FAILED + 1))
        fi
    done
    if [[ $FAILED -gt 0 ]]; then
        echo "[$TASK_NAME] $FAILED job(s) failed. Check *_v2.run.log files." >&2
        return 1
    fi
    echo "[$TASK_NAME] All v2 in-dist jobs complete."
}

if [[ "$TASK" == "pusht" ]]; then
    rerun_task pusht 0
elif [[ "$TASK" == "tworoom" ]]; then
    rerun_task tworoom 0
else
    echo "Running Push-T first (GPUs 0-4), then TwoRoom (GPUs 0-4)."
    rerun_task pusht 0
    rerun_task tworoom 0
fi

echo ""
echo "Re-runs complete.  Run analyse_gap_results.py / analyse_gap_tworoom.py"
echo "to see updated c_act in-distribution results (Gap-A)."
echo "Then run: python analyse_probe_learning_curve.py --task <task>"
echo "to generate the probe learning curve (W9)."
