"""
Experiment 1: Encoder ↔ Predictor Centroid Alignment

Tests whether the predictor's local experts (centroids at time t) can linearly
predict the encoder's local experts at the next frame (t+1).

Method
------
For each (predictor layer m, encoder layer l) pair, we fit a ridge-regression map

    pred_centroid[t, m, :]  →  enc_centroid[t+1, l, :]

using cross-validated RidgeCV on PCA-compressed representations (n_pca per side).
The weighted R² (weights = encoder PCA explained-variance ratios) is reported as
the alignment score.

A null model (time-shuffled predictor centroids) establishes the chance level.

Multiple .pt files can be supplied; trajectories are concatenated before fitting.

Outputs (in --output dir)
-------------------------
  r2_heatmap.pdf          — (enc_layers × pred_layers) heatmap of alignment R²
  r2_best_pred_layer.pdf  — for each enc layer, best pred layer R² vs. null
  results.csv             — full (enc_layer, pred_layer, r2, r2_null) table
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_files(paths: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """
    Load and concatenate encoder/predictor centroids from .pt files.
    Files missing predictor_centroids are skipped with a warning.

    Returns
    -------
    enc  : (N, L_enc, D_enc)
    pred : (N, L_pred, D_pred)   — NaN rows included (terminal frames)
    """
    enc_list, pred_list = [], []
    for p in paths:
        data = torch.load(p, map_location="cpu", weights_only=False)
        if not isinstance(data, dict) or "centroids" not in data:
            print(f"  skip {p}: missing 'centroids' key")
            continue
        if "predictor_centroids" not in data:
            print(f"  skip {p}: missing 'predictor_centroids' — run without --no-predictor")
            continue
        enc  = data["centroids"].float().numpy()           # (T, L_enc, D_enc)
        pred = data["predictor_centroids"].float().numpy() # (T, L_pred, D_pred)
        # align lengths (predictor may be shorter by 1 due to terminal NaN)
        T = min(enc.shape[0], pred.shape[0])
        enc_list.append(enc[:T])
        pred_list.append(pred[:T])
        print(f"  {p}: T={T}, enc({enc.shape[1]},{enc.shape[2]}), pred({pred.shape[1]},{pred.shape[2]})")
    if not enc_list:
        raise RuntimeError("No valid .pt files found.")
    return np.concatenate(enc_list, axis=0), np.concatenate(pred_list, axis=0)


# ---------------------------------------------------------------------------
# Core regression
# ---------------------------------------------------------------------------

def _valid_pairs(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop rows where either x or y contains NaN."""
    mask = ~(np.isnan(x).any(axis=1) | np.isnan(y).any(axis=1))
    return x[mask], y[mask]


def _pca_compress(x: np.ndarray, n: int) -> tuple[np.ndarray, PCA]:
    n = min(n, x.shape[0] - 1, x.shape[1])
    pca = PCA(n_components=n)
    return pca.fit_transform(x), pca


def compute_r2(
    pred_all: np.ndarray,   # (N, D_pred)
    enc_all: np.ndarray,    # (N, D_enc)
    n_pca: int = 32,
    cv: int = 5,
    shuffle_null: bool = False,
    rng: np.random.Generator | None = None,
) -> float:
    """Weighted cross-validated R² of predicting enc from pred."""
    x, y = _valid_pairs(pred_all, enc_all)
    if len(x) < cv + 2:
        return float("nan")

    if shuffle_null:
        rng = rng or np.random.default_rng(0)
        x = x[rng.permutation(len(x))]

    x_pca, _ = _pca_compress(x, n_pca)
    y_pca, pca_y = _pca_compress(y, n_pca)
    weights = pca_y.explained_variance_ratio_  # (n_pca_y,)

    alphas = np.logspace(-3, 4, 14)
    kf = KFold(n_splits=cv, shuffle=True, random_state=42)

    r2s = []
    for j in range(y_pca.shape[1]):
        best_r2 = -np.inf
        for alpha in alphas:
            fold_r2 = []
            for tr, te in kf.split(x_pca):
                reg = RidgeCV(alphas=[alpha])
                reg.fit(x_pca[tr], y_pca[tr, j])
                ss_res = ((y_pca[te, j] - reg.predict(x_pca[te])) ** 2).sum()
                ss_tot = ((y_pca[te, j] - y_pca[te, j].mean()) ** 2).sum()
                fold_r2.append(1 - ss_res / (ss_tot + 1e-12))
            best_r2 = max(best_r2, np.mean(fold_r2))
        r2s.append(best_r2)

    return float(np.average(r2s, weights=weights))


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_heatmap(r2_matrix: np.ndarray, r2_null: float, out_path: Path, fmt: str):
    L_enc, L_pred = r2_matrix.shape
    fig, ax = plt.subplots(figsize=(max(5, L_pred * 0.55), max(4, L_enc * 0.45)),
                           constrained_layout=True)
    vmax = max(r2_matrix.max(), 0.05)
    vmin = r2_matrix.min()
    im = ax.imshow(r2_matrix, aspect="auto", cmap="viridis",
                   vmin=vmin, vmax=vmax, origin="upper")
    ax.set_xlabel("Predictor layer", fontsize=9)
    ax.set_ylabel("Encoder layer", fontsize=9)
    ax.set_title(
        f"Alignment R² (enc_layer × pred_layer)\n"
        f"null R² ≈ {r2_null:.3f}  |  colour clipped to [{0:.2f}, {vmax:.2f}]",
        fontsize=9,
    )
    ax.set_xticks(range(L_pred))
    ax.set_yticks(range(L_enc))
    ax.tick_params(labelsize=7)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("Weighted R²", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    p = out_path.with_suffix(f".{fmt}")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    print(f"  saved → {p}")
    plt.close(fig)


def plot_best_layer(r2_matrix: np.ndarray, r2_null: float, out_path: Path, fmt: str):
    L_enc = r2_matrix.shape[0]
    best_r2 = r2_matrix.max(axis=1)   # (L_enc,)
    best_pred = r2_matrix.argmax(axis=1)

    fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
    x = np.arange(L_enc)
    ax.bar(x, best_r2, color="steelblue", alpha=0.85, label="best pred layer")
    ax.axhline(r2_null, color="tomato", ls="--", lw=1.2, label=f"null R² = {r2_null:.3f}")
    for xi, (r2, pl) in enumerate(zip(best_r2, best_pred)):
        if not np.isnan(r2):
            ax.text(xi, r2 + 0.002, f"p{pl}", ha="center", va="bottom", fontsize=6)
    ax.set_xlabel("Encoder layer", fontsize=9)
    ax.set_ylabel("Best weighted R²", fontsize=9)
    ax.set_title("Best predictor-layer alignment per encoder layer", fontsize=9)
    ax.legend(fontsize=8)
    ax.tick_params(labelsize=7)
    p = out_path.with_suffix(f".{fmt}")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    print(f"  saved → {p}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Encoder ↔ Predictor centroid alignment via cross-validated ridge regression.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("inputs", nargs="+", metavar="FILE.pt",
                   help=".pt files produced by compute_centroids.py (with predictor_centroids)")
    p.add_argument("--output", default="exp1_alignment",
                   help="Output directory")
    p.add_argument("--n-pca", type=int, default=32,
                   help="PCA components per side before regression")
    p.add_argument("--cv", type=int, default=5,
                   help="Cross-validation folds")
    p.add_argument("--enc-layers", nargs="+", type=int, default=None,
                   help="Encoder layer indices to evaluate (default: all)")
    p.add_argument("--pred-layers", nargs="+", type=int, default=None,
                   help="Predictor layer indices to evaluate (default: all)")
    p.add_argument("--fmt", default="pdf", choices=["pdf", "png", "svg"])
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading centroid files ...")
    enc, pred = load_files(args.inputs)   # (N, L_enc, D_enc), (N, L_pred, D_pred)
    N, L_enc, D_enc = enc.shape
    _, L_pred, D_pred = pred.shape
    print(f"Total frames: {N}  |  enc layers: {L_enc} D={D_enc}  |  pred layers: {L_pred} D={D_pred}")

    # Time-shift: pred[t] → enc[t+1]
    pred_x = pred[:-1]     # (N-1, L_pred, D_pred)
    enc_y  = enc[1:]       # (N-1, L_enc, D_enc)

    enc_layers  = args.enc_layers  or list(range(L_enc))
    pred_layers = args.pred_layers or list(range(L_pred))

    print(f"Evaluating {len(enc_layers)} enc layers × {len(pred_layers)} pred layers ...")

    rng = np.random.default_rng(0)
    r2_matrix  = np.full((len(enc_layers), len(pred_layers)), np.nan)
    null_scores = []

    records = []
    for i, el in enumerate(enc_layers):
        for j, pl in enumerate(pred_layers):
            r2 = compute_r2(
                pred_x[:, pl, :], enc_y[:, el, :],
                n_pca=args.n_pca, cv=args.cv,
            )
            r2_null = compute_r2(
                pred_x[:, pl, :], enc_y[:, el, :],
                n_pca=args.n_pca, cv=args.cv,
                shuffle_null=True, rng=rng,
            )
            r2_matrix[i, j] = r2
            null_scores.append(r2_null)
            records.append({"enc_layer": el, "pred_layer": pl,
                            "r2": r2, "r2_null": r2_null})
            print(f"  enc_L{el:02d} ← pred_L{pl:02d}:  R²={r2:.4f}  null={r2_null:.4f}")

    mean_null = float(np.nanmean(null_scores))

    # Save CSV
    df = pd.DataFrame(records)
    csv_path = out_dir / "results.csv"
    df.to_csv(csv_path, index=False)
    print(f"  saved → {csv_path}")

    # Plots
    plot_heatmap(r2_matrix, mean_null, out_dir / f"r2_heatmap", args.fmt)
    plot_best_layer(r2_matrix, mean_null, out_dir / f"r2_best_pred_layer", args.fmt)

    print(f"\nDone. Outputs in {out_dir}/")


if __name__ == "__main__":
    main()
