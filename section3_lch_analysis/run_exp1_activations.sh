#!/usr/bin/env bash
# run_exp1_activations.sh — Encoder ↔ Predictor Activation Alignment (baseline for Exp 1)
#
# Usage:
#   ./run_exp1_activations.sh [ENV] [EPISODES...] [EXTRA_ARGS...]
#
#   ENV      environment name  (default: pusht)
#   EPISODES space-separated episode indices (default: 0)
#
# Examples:
#   ./run_exp1_activations.sh
#   ./run_exp1_activations.sh pusht 0 1 2
#   ./run_exp1_activations.sh pusht 0 1 2 --n-pca 64 --cv 10
#
# Outputs: outputs/exp1_alignment_activations_<ENV>/

set -euo pipefail

ENV="${1:-pusht}"; shift || true

EPISODES=()
while [[ $# -gt 0 && "$1" != --* ]]; do
    EPISODES+=("$1"); shift
done
[[ ${#EPISODES[@]} -eq 0 ]] && EPISODES=(0)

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
OUTPUT_DIR="$SCRIPT_DIR/outputs/exp1_alignment_activations_${ENV}"

# ---------------------------------------------------------------------------
# Step 1: ensure activation files exist (need predictor activations)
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
            --save-pixels
    else
        echo "Found: $PT"
    fi
    HAS_PRED=$(python3 -c "
import torch, sys
d = torch.load('$PT', map_location='cpu', weights_only=False)
print('yes' if isinstance(d,dict) and 'predictor_activations' in d else 'no')
")
    if [[ "$HAS_PRED" == "no" ]]; then
        echo "WARNING: $PT lacks predictor_activations — recomputing ..."
        python3 "$SCRIPT_DIR/compute_activations.py" \
            --checkpoint "$CKPT_OBJECT" \
            --source      "$DATASET" \
            --episode     "$EP" \
            --device      "$DEVICE" \
            --output      "$PT" \
            --save-pixels
    fi
    PT_FILES+=("$PT")
done

# ---------------------------------------------------------------------------
# Step 2: run alignment analysis
# ---------------------------------------------------------------------------
echo
echo "=== Running Experiment 1 (Activations): Encoder ↔ Predictor Alignment ==="
python3 "$SCRIPT_DIR/experiments/exp1_alignment_activations.py" \
    "${PT_FILES[@]}" \
    --output "$OUTPUT_DIR" \
    "$@"

echo
echo "Done. Results in $OUTPUT_DIR/"
