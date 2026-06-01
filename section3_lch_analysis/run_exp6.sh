#!/usr/bin/env bash
# run_exp6.sh — Pixel-Space Local Centroid (Saliency Maps)
#
# Usage:
#   ./run_exp6.sh [ENV] [EPISODE] [EXTRA_ARGS...]
#
#   ENV     environment name (default: pusht)
#   EPISODE episode index    (default: 0)
#
# Examples:
#   ./run_exp6.sh
#   ./run_exp6.sh pusht 0 --n-frames 30 --n-smooth 50 --animate
#   ./run_exp6.sh tworooms 1 --frame-indices 0 50 100 150 --noise-std 0.10
#   ./run_exp6.sh pusht 0 --n-smooth 30 --animate --anim-fmt gif
#
# Outputs: exp6_pixel_saliency_<ENV>_ep<EPISODE>/

set -euo pipefail

ENV="${1:-pusht}";  shift || true
EPISODE="${1:-0}";  shift || true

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
OUTPUT_DIR="$SCRIPT_DIR/outputs/exp6_pixel_saliency_${ENV}_ep${EPISODE}"

echo "=== Running Experiment 6: Pixel-Space Local Centroid Saliency ==="
echo "  env=$ENV  episode=$EPISODE  device=$DEVICE"

python3 "$SCRIPT_DIR/experiments/exp6_pixel_saliency.py" \
    --checkpoint "$CKPT_OBJECT" \
    --source      "$DATASET" \
    --episode     "$EPISODE" \
    --device      "$DEVICE" \
    --output      "$OUTPUT_DIR" \
    "$@"

echo
echo "Done. Results in $OUTPUT_DIR/"
