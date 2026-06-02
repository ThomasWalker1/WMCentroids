#!/usr/bin/env bash
# run_ood_adaptive.sh — OOD adaptive replanning experiment
#
# Runs two batches:
#   1. OOD re-runs (budget=100) with proper logging — existing ood_clean_s*.txt
#      results are correct but .log.json files are truncated stubs.
#   2. OOD extended budget (budget=200) — new, needed for adaptive replanning comparison.
#
# Outputs to $STABLEWM_HOME/{pusht,tworoom}/gap_exp/:
#   ood_rerun_s{seed}.txt / .log.json   (re-run, budget=100)
#   ood_budget200_s{seed}.txt / .log.json (new, budget=200)
#
# Usage:
#   bash run_ood_adaptive.sh [pusht|tworoom|both]  (default: both)

set -euo pipefail
cd "$(dirname "$0")"

STABLEWM_HOME="${STABLEWM_HOME:-${HOME}/.stable-wm}"
export STABLEWM_HOME MUJOCO_GL=osmesa

VENV="$(dirname "$0")/.venv/bin/python"
EVAL="eval_feature_dict.py"
SEEDS=(40 41 42 43 44)
TASKS=("pusht" "tworoom")
TASK_ARG="${1:-both}"

if [[ "$TASK_ARG" == "pusht" ]];   then TASKS=("pusht"); fi
if [[ "$TASK_ARG" == "tworoom" ]]; then TASKS=("tworoom"); fi

# ---------------------------------------------------------------------------
# run_batch BUDGET TAG  — launches all jobs directly (no subshell), then waits
# ---------------------------------------------------------------------------
run_batch() {
    local BUDGET=$1 TAG=$2
    echo ""
    echo "=== Batch: OOD budget=${BUDGET} (${TAG}) ==="
    local PIDS=() GPU=0

    for TASK in "${TASKS[@]}"; do
        for SEED in "${SEEDS[@]}"; do
            local OUT_FILE="${TASK}/gap_exp/ood_${TAG}_s${SEED}.txt"
            local OUT_DIR="$STABLEWM_HOME/${TASK}/gap_exp"
            local LOG="$OUT_DIR/ood_${TAG}_s${SEED}.run.log"
            if [[ -f "$STABLEWM_HOME/$OUT_FILE" ]]; then
                echo "  [${TASK}] ood_${TAG}_s${SEED} already exists — skipping."
            else
                CUDA_VISIBLE_DEVICES=$GPU "$VENV" "$EVAL" \
                    --config-name="$TASK" \
                    policy="${TASK}/lewm" solver=cem \
                    seed="$SEED" \
                    "eval.goal_offset_steps=75" \
                    "eval.eval_budget=$BUDGET" \
                    "output.filename=$OUT_FILE" \
                    > "$LOG" 2>&1 &
                local PID=$!
                PIDS+=("$PID")
                echo "  [${TASK}] seed=${SEED} on GPU ${GPU} (PID ${PID})"
            fi
            GPU=$(( (GPU + 1) % 8 ))
        done
    done

    if [[ ${#PIDS[@]} -eq 0 ]]; then
        echo "  All jobs already done."
        return 0
    fi

    echo "Waiting for ${#PIDS[@]} jobs..."
    local FAILED=0
    for PID in "${PIDS[@]}"; do
        if ! wait "$PID"; then
            echo "WARNING: PID=$PID failed" >&2
            FAILED=$((FAILED + 1))
        fi
    done
    [[ $FAILED -gt 0 ]] && echo "$FAILED job(s) failed — check *.run.log files." >&2
    echo "Batch done."
}

run_batch 100 rerun
run_batch 200 budget200

echo ""
echo "All OOD adaptive replanning evals complete."
echo "Run: python analyse_ood_adaptive.py"
