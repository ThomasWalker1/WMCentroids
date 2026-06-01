#!/usr/bin/env bash
# run_exp5_activations.sh — Expert vs. Frame-Shuffled Activation Structure (baseline for Exp 5)
#
# Usage:
#   ./run_exp5_activations.sh [ENV] [EPISODES...] [EXTRA_ARGS...]
#
#   ENV      environment name  (default: pusht)
#   EPISODES episode indices   (default: 0 1 2 3 4)
#
# Examples:
#   ./run_exp5_activations.sh
#   ./run_exp5_activations.sh pusht 0 1 2 3 --layers 0 3 6 11
#   ./run_exp5_activations.sh tworooms 0 1 2 3 4 --pca-layers 0 6 --fmt png
#
# Outputs: outputs/exp5_expert_vs_random_activations_<ENV>/

set -euo pipefail

ENV="${1:-pusht}"; shift || true

EPISODES=()
while [[ $# -gt 0 && "$1" != --* ]]; do
    EPISODES+=("$1"); shift
done
[[ ${#EPISODES[@]} -eq 0 ]] && EPISODES=(0 1 2 3 4)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

STABLEWM_HOME="${STABLEWM_HOME:-${HOME}/.stable-wm}"
export STABLEWM_HOME

CKPT_OBJECT="$STABLEWM_HOME/$ENV/lewm_object.ckpt"
declare -A DATASET_NAME=(
    [pusht]="pusht_expert_train"
    [cube]="ogbench/cube_single_expert"
    [tworooms]="tworoom"
    [reacher]="reacher"
)
DATASET="${DATASET_NAME[$ENV]:-}"
if [[ -z "$DATASET" ]]; then
    echo "Unknown environment: $ENV"; exit 1
fi

DEVICE="${DEVICE:-$(python3 -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')")}"
OUTPUT_DIR="$SCRIPT_DIR/outputs/exp5_expert_vs_random_activations_${ENV}"

# ---------------------------------------------------------------------------
# Step 1: ensure activation files exist
# ---------------------------------------------------------------------------
PT_FILES=()
for EP in "${EPISODES[@]}"; do
    PT="activations_${ENV}_ep${EP}.pt"
    if [[ ! -f "$PT" ]]; then
        echo "=== Computing activations for episode $EP ==="
        python3 "$SCRIPT_DIR/compute_activations.py" \
            --checkpoint "$CKPT_OBJECT" \
            --source      "$DATASET" \
            --episode     "$EP" \
            --device      "$DEVICE" \
            --output      "$PT" \
            --no-predictor
    else
        echo "Found: $PT"
    fi
    PT_FILES+=("$PT")
done

# ---------------------------------------------------------------------------
# Step 2: run structure comparison
# ---------------------------------------------------------------------------
echo
echo "=== Running Experiment 5 (Activations): Expert vs. Frame-Shuffled ==="
python3 "$SCRIPT_DIR/experiments/exp5_expert_vs_random_activations.py" \
    "${PT_FILES[@]}" \
    --output "$OUTPUT_DIR" \
    "$@"

echo
echo "Done. Results in $OUTPUT_DIR/"
