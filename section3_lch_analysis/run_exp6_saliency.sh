#!/usr/bin/env bash
# run_exp6_saliency.sh — Pixel-space saliency maps (raw centroid, local centroid, IG)
#
# Usage:
#   ./run_exp6_saliency.sh [ENV] [EPISODE] [EXTRA_ARGS...]
#
#   ENV     environment name  (default: pusht)
#   EPISODE episode index     (default: 0)
#
# Examples:
#   ./run_exp6_saliency.sh
#   ./run_exp6_saliency.sh pusht 0 --n-frames 20 --fmt png
#   ./run_exp6_saliency.sh pusht 0 --animate --anim-fmt gif
#
# Outputs: outputs/exp6_pixel_saliency_<ENV>_ep<EP>/

set -euo pipefail

ENV="${1:-pusht}"; shift || true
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

echo "=== Experiment 6: Pixel Saliency Maps ==="
echo "  env:      $ENV"
echo "  episode:  $EPISODE"
echo "  device:   $DEVICE"
echo "  output:   $OUTPUT_DIR"
echo

python3 "$SCRIPT_DIR/experiments/exp6_pixel_saliency.py" \
    --checkpoint    "$CKPT_OBJECT" \
    --source        "$DATASET" \
    --episode       "$EPISODE" \
    --device        "$DEVICE" \
    --output        "$OUTPUT_DIR" \
    --modules       encoder \
    --n-frames      20 \
    --n-smooth      50 \
    --noise-stds    0.025 0.05 0.10 \
    --n-ig-steps    100 \
    --ig-baseline   black \
    --gradcam-layer -2 \
    --patch-size    0 \
    --metric-steps  50 \
    --fmt           pdf \
    "$@"

echo
echo "Done. Results in $OUTPUT_DIR/"
