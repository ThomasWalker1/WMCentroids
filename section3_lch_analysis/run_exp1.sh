#!/usr/bin/env bash
# run_exp1.sh — Encoder ↔ Predictor Centroid Alignment
#
# Usage:
#   ./run_exp1.sh [ENV] [EPISODES...] [EXTRA_ARGS...]
#
#   ENV      environment name  (default: pusht)
#   EPISODES space-separated episode indices (default: 0)
#
# Examples:
#   ./run_exp1.sh
#   ./run_exp1.sh pusht 0 1 2
#   ./run_exp1.sh pusht 0 1 2 --n-pca 64 --cv 10
#
# This script:
#   1. Ensures centroid .pt files exist for each episode (runs compute_centroids.py
#      with --save-pixels if they are missing).
#   2. Runs exp1_alignment.py on the collected .pt files.
#
# Outputs: exp1_alignment_<ENV>/

set -euo pipefail

ENV="${1:-pusht}"; shift || true

# Collect episode indices until we hit an option flag or run out of args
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
OUTPUT_DIR="$SCRIPT_DIR/outputs/exp1_alignment_${ENV}"

# ---------------------------------------------------------------------------
# Step 1: ensure centroid files exist (need predictor centroids → no --no-predictor)
# ---------------------------------------------------------------------------
PT_FILES=()
for EP in "${EPISODES[@]}"; do
    PT="centroids_${ENV}_ep${EP}.pt"
    if [[ ! -f "$PT" ]]; then
        echo "=== Computing centroids for episode $EP ==="
        python3 "$SCRIPT_DIR/compute_centroids.py" \
            --checkpoint "$CKPT_OBJECT" \
            --source      "$DATASET" \
            --episode     "$EP" \
            --device      "$DEVICE" \
            --output      "$PT" \
            --save-pixels
    else
        echo "Found: $PT"
    fi
    # Verify it contains predictor_centroids
    HAS_PRED=$(python3 -c "
import torch, sys
d = torch.load('$PT', map_location='cpu', weights_only=False)
print('yes' if isinstance(d,dict) and 'predictor_centroids' in d else 'no')
")
    if [[ "$HAS_PRED" == "no" ]]; then
        echo "WARNING: $PT lacks predictor_centroids — recomputing ..."
        python3 "$SCRIPT_DIR/compute_centroids.py" \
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
echo "=== Running Experiment 1: Encoder ↔ Predictor Alignment ==="
python3 "$SCRIPT_DIR/experiments/exp1_alignment.py" \
    "${PT_FILES[@]}" \
    --output "$OUTPUT_DIR" \
    "$@"

echo
echo "Done. Results in $OUTPUT_DIR/"
