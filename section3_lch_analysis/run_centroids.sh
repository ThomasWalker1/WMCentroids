#!/usr/bin/env bash
# run_centroids.sh — download checkpoint + dataset, then compute LCH centroids.
#
# Usage:
#   ./run_centroids.sh [ENV] [EPISODE] [EXTRA_ARGS...]
#
#   ENV        one of: pusht (default), cube, tworooms, reacher
#   EPISODE    episode index in the dataset (default: 0)
#   EXTRA_ARGS forwarded to compute_centroids.py (e.g. --batch-size 4 --save-pixels)
#
# Optional env vars:
#   STABLEWM_HOME   where checkpoints and datasets live (default: ~/.stable_worldmodel)
#   HF_TOKEN        HuggingFace token for authenticated downloads (avoids rate limits)
#   DEVICE          cpu / cuda  (default: auto-detected by compute_centroids.py)
#
# Examples:
#   ./run_centroids.sh
#   ./run_centroids.sh pusht 3 --batch-size 4 --save-pixels
#   ./run_centroids.sh cube 0 --output cube_centroids.pt

set -euo pipefail

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
ENV="${1:-pusht}"; shift || true
EPISODE="${1:-0}";  shift || true
# remaining args are forwarded to compute_centroids.py

STABLEWM_HOME="${STABLEWM_HOME:-${HOME}/.stable-wm}"
export STABLEWM_HOME   # picked up by swm.data.HDF5Dataset via os.environ
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Dataset names per environment (must match what swm.data.HDF5Dataset resolves:
#   path = $STABLEWM_HOME/<name>.h5)
declare -A DATASET_NAME=(
    [pusht]="pusht_expert_train"
    [cube]="ogbench/cube_single_expert"   # train config: ogbench/cube_single_expert
    [tworooms]="tworoom"
    [reacher]="reacher"
)

# HuggingFace repos
HF_MODEL_REPO="quentinll/lewm-${ENV}"
HF_DATA_REPO="quentinll/lewm-${ENV}"

DATASET="${DATASET_NAME[$ENV]:-}"
if [[ -z "$DATASET" ]]; then
    echo "Unknown environment: $ENV  (choose: pusht, cube, tworooms, reacher)"
    exit 1
fi

CKPT_DIR="$STABLEWM_HOME/$ENV"
CKPT_OBJECT="$CKPT_DIR/lewm_object.ckpt"
H5_FILE="$STABLEWM_HOME/${DATASET}.h5"
OUTPUT="centroids_${ENV}_ep${EPISODE}.pt"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
activate() { :; }   # conda env is activated by the user before running this script

hf_download_file() {
    # hf_download_file <repo> <filename> <local_path> [--dataset]
    local repo="$1" filename="$2" dest="$3" repo_type="${4:-}"
    activate
    python3 - <<PYEOF
from huggingface_hub import hf_hub_download
import shutil, os

kwargs = {"repo_id": "$repo", "filename": "$filename"}
if "$repo_type" == "--dataset":
    kwargs["repo_type"] = "dataset"
if token := os.environ.get("HF_TOKEN"):
    kwargs["token"] = token

path = hf_hub_download(**kwargs)
os.makedirs(os.path.dirname("$dest") or ".", exist_ok=True)
shutil.copy2(path, "$dest")
print(f"Downloaded: $dest")
PYEOF
}

# ---------------------------------------------------------------------------
# Step 1: checkpoint
# ---------------------------------------------------------------------------
echo
echo "=== Checkpoint ==="

if [[ -f "$CKPT_OBJECT" ]]; then
    echo "Already exists: $CKPT_OBJECT"
else
    mkdir -p "$CKPT_DIR"

    echo "Downloading weights from $HF_MODEL_REPO ..."
    hf_download_file "$HF_MODEL_REPO" "weights.pt"  "$CKPT_DIR/weights.pt"
    hf_download_file "$HF_MODEL_REPO" "config.json" "$CKPT_DIR/config.json"

    echo "Converting to object checkpoint ..."
    activate
    python3 - <<PYEOF
import json, sys, torch
from pathlib import Path
from transformers import ViTConfig, ViTModel

sys.path.insert(0, "$SCRIPT_DIR")
from jepa import JEPA
from module import ARPredictor, Embedder, MLP

src = Path("$CKPT_DIR")
out = Path("$CKPT_OBJECT")

cfg = json.loads((src / "config.json").read_text())

# Build the ViT directly from transformers, matching stable_pretraining.backbone.utils.vit_hf
_SIZE_CONFIGS = {
    "tiny":  {"hidden_size": 192,  "num_hidden_layers": 12, "num_attention_heads": 3},
    "small": {"hidden_size": 384,  "num_hidden_layers": 12, "num_attention_heads": 6},
    "base":  {"hidden_size": 768,  "num_hidden_layers": 12, "num_attention_heads": 12},
    "large": {"hidden_size": 1024, "num_hidden_layers": 24, "num_attention_heads": 16},
}
enc_cfg = cfg["encoder"]
params = _SIZE_CONFIGS[enc_cfg["size"]].copy()
params["intermediate_size"] = params["hidden_size"] * 4
params["image_size"]  = enc_cfg["image_size"]
params["patch_size"]  = enc_cfg["patch_size"]
vit_config = ViTConfig(**params)
encoder = ViTModel(vit_config, add_pooling_layer=False, use_mask_token=False)
encoder.config.interpolate_pos_encoding = True

def make_mlp(k):
    norm_cfg = cfg[k].get("norm_fn", {})
    norm_fn = torch.nn.BatchNorm1d if "BatchNorm" in norm_cfg.get("_target_", "") else torch.nn.LayerNorm
    return MLP(
        input_dim=cfg[k]["input_dim"],
        output_dim=cfg[k]["output_dim"],
        hidden_dim=cfg[k]["hidden_dim"],
        norm_fn=norm_fn,
    )

model = JEPA(
    encoder=encoder,
    predictor=ARPredictor(**{k: v for k, v in cfg["predictor"].items() if not k.startswith("_")}),
    action_encoder=Embedder(**{k: v for k, v in cfg["action_encoder"].items() if not k.startswith("_")}),
    projector=make_mlp("projector"),
    pred_proj=make_mlp("pred_proj"),
)

sd = torch.load(src / "weights.pt", map_location="cpu", weights_only=False)
model.load_state_dict(sd, strict=True)

out.parent.mkdir(parents=True, exist_ok=True)
torch.save(model, out)
print(f"Saved: {out}")
PYEOF
fi

# ---------------------------------------------------------------------------
# Step 2: dataset
# ---------------------------------------------------------------------------
echo
echo "=== Dataset ==="

if [[ -f "$H5_FILE" ]]; then
    echo "Already exists: $H5_FILE"
else
    mkdir -p "$(dirname "$H5_FILE")"

    # pusht ships a bare .h5.zst; others are .tar.zst archives
    if [[ "$ENV" == "pusht" ]]; then
        COMPRESSED="$STABLEWM_HOME/${DATASET}.h5.zst"
        echo "Downloading ${DATASET}.h5.zst from $HF_DATA_REPO ..."
        hf_download_file "$HF_DATA_REPO" "${DATASET}.h5.zst" "$COMPRESSED" "--dataset"

        echo "Decompressing ..."
        zstd -d "$COMPRESSED" -o "$H5_FILE"
        rm "$COMPRESSED"
    else
        ARCHIVE="$STABLEWM_HOME/${ENV}_data.tar.zst"
        # Infer the archive filename from the repo listing
        ARCHIVE_NAME=$(python3 -c "
from huggingface_hub import list_repo_files
import os
for f in list_repo_files('$HF_DATA_REPO', repo_type='dataset'):
    if f.endswith('.tar.zst'):
        print(f)
        break
")
        echo "Downloading ${ARCHIVE_NAME} from $HF_DATA_REPO ..."
        hf_download_file "$HF_DATA_REPO" "$ARCHIVE_NAME" "$ARCHIVE" "--dataset"

        echo "Decompressing ..."
        tar --zstd -xvf "$ARCHIVE" -C "$STABLEWM_HOME"
        rm "$ARCHIVE"

        # Rename extracted file to canonical dataset name if needed
        if [[ ! -f "$H5_FILE" ]]; then
            FOUND=$(find "$STABLEWM_HOME" -maxdepth 1 -name "*.h5" | head -1)
            if [[ -n "$FOUND" && "$FOUND" != "$H5_FILE" ]]; then
                mv "$FOUND" "$H5_FILE"
                echo "Renamed $FOUND → $H5_FILE"
            fi
        fi
    fi

    echo "Dataset ready: $H5_FILE"
fi

# ---------------------------------------------------------------------------
# Step 3: compute centroids
# ---------------------------------------------------------------------------
echo
echo "=== Computing centroids ==="

# Detect best available device (honour caller-supplied DEVICE env var)
activate
DEVICE="${DEVICE:-$(python3 -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')")}"
echo "  env=$ENV  episode=$EPISODE  device=$DEVICE  output=$OUTPUT"

python3 "$SCRIPT_DIR/compute_centroids.py" \
    --checkpoint "$CKPT_OBJECT" \
    --source      "$DATASET" \
    --episode     "$EPISODE" \
    --device      "$DEVICE" \
    --output      "$OUTPUT" \
    --save-pixels \
    "$@"

# ---------------------------------------------------------------------------
# Step 4: analyse + visualise
# ---------------------------------------------------------------------------
ANALYSIS_DIR="${OUTPUT%.pt}_analysis"
echo
echo "=== Analysing centroids ==="
python3 "$SCRIPT_DIR/analyze_centroids.py" \
    "$OUTPUT" \
    --output "$ANALYSIS_DIR" \
    --animate

echo
echo "Done."
echo "  centroids : $OUTPUT"
echo "  analysis  : $ANALYSIS_DIR/"
echo "    encoder/pca.pdf  encoder/timeseries.pdf  encoder/thumbnails.pdf ..."
echo "    predictor/pca.pdf  predictor/timeseries.pdf  (if actions were available)"
