"""
Experiment 5: Expert vs. Frame-Shuffled Centroid Structure

The LCH predicts that expert trajectories (which follow the task-relevant region
of input space) will produce more *linearly structured* centroid paths than
temporally-shuffled trajectories that break causal coherence.

We use frame-shuffling as a null model because it preserves the marginal
distribution of centroids (same set of local experts) while destroying the
temporal structure.  Any difference in geometric path properties therefore
reflects the sequential, causal nature of the expert behaviour.

Metrics (computed per layer, for expert and shuffled)
------------------------------------------------------
  pca_var12     — PCA variance explained by PC1 + PC2  (higher → more linear)
  path_length   — total path length in PCA space  ∑ ‖c_{t+1} − c_t‖
  end_to_end    — ‖c_T − c_0‖
  straightness  — end_to_end / path_length  ∈ [0, 1]  (1 → perfectly straight)
  autocorr      — lag-1 vector autocorrelation  Σ(Δc_t·Δc_{t+1}) / Σ‖Δc_t‖²  (higher → smoother trajectory)
  pca_entropy   — entropy of the explained-variance spectrum  (lower → more linear)

Multiple .pt files are accepted and pooled; each trajectory is shuffled
independently before pooling.

Outputs (in --output dir)
-------------------------
  [module]_metrics_per_layer.pdf  — side-by-side bars for each metric
  [module]_pca_comparison.pdf     — PCA scatter (expert vs. shuffled) for selected layers
  results.csv                     — full numerical table including module distinction
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.decomposition import PCA


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_files(paths: list[str]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    episodes_enc = []
    episodes_pred = []
    
    for p in paths:
        data = torch.load(p, map_location="cpu", weights_only=False)
        enc, pred = None, None
        
        if isinstance(data, dict):
            # Try to fetch encoder centroids
            enc_raw = data.get("centroids", data.get("encoder_centroids"))
            if enc_raw is not None:
                enc = enc_raw.float().numpy()
                episodes_enc.append(enc)
            
            # Try to fetch predictor centroids
            pred_raw = data.get("predictor_centroids")
            if pred_raw is not None:
                pred = pred_raw.float().numpy()
                episodes_pred.append(pred)
        else:
            # Fallback for old formatting
            enc = data.float().numpy()
            episodes_enc.append(enc)

        print(f"  {p}:")
        if enc is not None:
            print(f"    Encoder:   T={enc.shape[0]}, L={enc.shape[1]}, D={enc.shape[2]}")
        if pred is not None:
            print(f"    Predictor: T={pred.shape[0]}, L={pred.shape[1]}, D={pred.shape[2]}")
            
    return episodes_enc, episodes_pred


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _pca2(X: np.ndarray) -> tuple[np.ndarray, PCA]:
    """Fit 2-D PCA ignoring NaN rows; return projected array (NaN rows kept as NaN)."""
    valid = ~np.isnan(X).any(axis=1)
    if valid.sum() < 3:
        return np.full((len(X), 2), np.nan), None
    pca = PCA(n_components=min(2, X.shape[1]))
    out = np.full((len(X), 2), np.nan)
    out[valid] = pca.fit_transform(X[valid])
    return out, pca


def compute_metrics(C: np.ndarray) -> dict:
    """
    C : (T, D) centroid sequence for one layer.
    Returns dict of scalar metrics.
    """
    valid = ~np.isnan(C).any(axis=1)
    Cv = C[valid]

    if len(Cv) < 4:
        return {k: np.nan for k in
                ["pca_var12", "path_length", "end_to_end", "straightness",
                 "autocorr", "pca_entropy"]}

    # PCA structure
    n_comp = min(len(Cv) - 1, Cv.shape[1])
    pca = PCA(n_components=n_comp)
    pca.fit(Cv)
    evr = pca.explained_variance_ratio_
    pca_var12 = float(evr[:2].sum())

    # Entropy of the spectrum (lower = more concentrated = more linear)
    evr_safe = evr + 1e-12
    pca_entropy = float(-np.sum(evr_safe * np.log(evr_safe)))

    # Path geometry (in full D-dim space)
    deltas = np.diff(Cv, axis=0)                          # (T-1, D)
    step_norms = np.linalg.norm(deltas, axis=1)           # (T-1,)
    path_length = float(step_norms.sum())
    end_to_end  = float(np.linalg.norm(Cv[-1] - Cv[0]))
    straightness = end_to_end / (path_length + 1e-12)

    if len(step_norms) > 2:
        autocorr = float(
            np.sum(deltas[:-1] * deltas[1:]) / (np.sum(deltas * deltas) + 1e-12)
        )
    else:
        autocorr = np.nan

    return {
        "pca_var12":   pca_var12,
        "path_length": path_length,
        "end_to_end":  end_to_end,
        "straightness": straightness,
        "autocorr":    autocorr,
        "pca_entropy": pca_entropy,
    }


def pool_metrics(
    episodes: list[np.ndarray],   # each (T_i, D)
    shuffle: bool,
    rng: np.random.Generator,
) -> dict[str, list[float]]:
    """
    Compute metrics per episode (optionally shuffled) and return pooled lists.
    Returns dict: metric_name → list of values (one per episode).
    """
    pooled: dict[str, list] = {}
    for ep in episodes:
        if shuffle:
            perm = rng.permutation(len(ep))
            ep = ep[perm]
        m = compute_metrics(ep)
        for k, v in m.items():
            pooled.setdefault(k, []).append(v)
    return pooled


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

METRIC_LABELS = {
    "pca_var12":    "PCA var. PC1+PC2 ↑",
    "straightness": "Path straightness ↑",
    "autocorr":     "Vector autocorr. ↑",
    "pca_entropy":  "PCA spectrum entropy ↓",
    "path_length":  "Path length (raw D)",
    "end_to_end":   "End-to-end distance",
}

def plot_metrics_per_layer(
    layers: list[int],
    expert_metrics:  dict[int, dict],   # layer → metric → list[float]
    shuffle_metrics: dict[int, dict],
    out_path: Path,
    fmt: str,
    module_name: str,
):
    metric_keys = ["pca_var12", "straightness", "autocorr", "pca_entropy"]
    fig, axes = plt.subplots(
        2, 2, figsize=(11, 7), constrained_layout=True
    )
    axes = axes.flat

    x = np.arange(len(layers))
    w = 0.38

    for ax, key in zip(axes, metric_keys):
        exp_means = [np.nanmean(expert_metrics[l][key])  for l in layers]
        exp_stds  = [np.nanstd(expert_metrics[l][key])   for l in layers]
        shu_means = [np.nanmean(shuffle_metrics[l][key]) for l in layers]
        shu_stds  = [np.nanstd(shuffle_metrics[l][key])  for l in layers]

        ax.bar(x - w/2, exp_means, w, yerr=exp_stds,
               color="steelblue", alpha=0.85, label="expert",    capsize=3)
        ax.bar(x + w/2, shu_means, w, yerr=shu_stds,
               color="tomato",    alpha=0.75, label="shuffled",  capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels([f"L{l}" for l in layers], fontsize=7)
        ax.set_ylabel(METRIC_LABELS.get(key, key), fontsize=8)
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)

    fig.suptitle(f"Expert vs. frame-shuffled centroid path metrics ({module_name.capitalize()})", fontsize=10)
    p = out_path.with_suffix(f".{fmt}")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    print(f"  saved → {p}")
    plt.close(fig)


def plot_pca_comparison(
    episodes: list[np.ndarray],    # each (T_i, D) for one layer
    selected_layers_label: list[int],
    layer_idx: int,
    out_path: Path,
    fmt: str,
    rng: np.random.Generator,
    module_name: str,
    n_episodes_show: int = 3,
):
    """Side-by-side PCA scatter: expert (left) vs. shuffled (right) for one layer."""
    eps = episodes[:n_episodes_show]
    tab = plt.colormaps["tab10"]
    fig, (ax_exp, ax_shu) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)

    for title, ax, do_shuffle in [
        ("Expert", ax_exp, False),
        ("Shuffled", ax_shu, True),
    ]:
        # fit shared PCA on all (possibly shuffled) data
        chunks = []
        for ep in eps:
            ep_use = ep[rng.permutation(len(ep))] if do_shuffle else ep
            mask = ~np.isnan(ep_use).any(axis=1)
            chunks.append(ep_use[mask])
        combined = np.concatenate(chunks, axis=0)
        pca = PCA(n_components=2).fit(combined)
        evr = pca.explained_variance_ratio_

        for ep_i, ep in enumerate(eps):
            ep_use = ep[rng.permutation(len(ep))] if do_shuffle else ep
            mask = ~np.isnan(ep_use).any(axis=1)
            xy = pca.transform(ep_use[mask])
            t_norm = np.linspace(0, 1, len(xy))
            col = tab(ep_i / max(len(eps) - 1, 1))
            ax.scatter(xy[:, 0], xy[:, 1], c=t_norm, cmap="plasma",
                       s=8, alpha=0.6, edgecolors="none", zorder=3)
            ax.plot(xy[:, 0], xy[:, 1], color=col, lw=0.6, alpha=0.4)

        ax.set_title(f"{title}  (layer {layer_idx})", fontsize=9)
        ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)", fontsize=8)
        ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)", fontsize=8)
        ax.tick_params(labelsize=7)

    fig.suptitle(f"Expert vs. Shuffled — {module_name} layer {layer_idx}", fontsize=9)
    p = out_path.with_suffix(f".{fmt}")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    print(f"  saved → {p}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI & Main Logic
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Compare expert vs. frame-shuffled centroid path structure.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("inputs", nargs="+", metavar="FILE.pt",
                   help=".pt centroid files (one per episode)")
    p.add_argument("--output", default="exp5_expert_vs_random",
                   help="Output directory")
    
    p.add_argument("--layers", nargs="+", type=int, default=None,
                   help="Encoder layers to analyse (default: 6 evenly spaced)")
    p.add_argument("--pca-layers", nargs="+", type=int, default=None,
                   help="Layers for encoder PCA comparison plot (default: first selected layer)")
                   
    p.add_argument("--pred-layers", nargs="+", type=int, default=None,
                   help="Predictor layers to analyse (default: 6 evenly spaced)")
    p.add_argument("--pred-pca-layers", nargs="+", type=int, default=None,
                   help="Layers for predictor PCA comparison plot (default: first selected layer)")
                   
    p.add_argument("--fmt", default="pdf", choices=["pdf", "png", "svg"])
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def run_analysis(
    episodes_all: list[np.ndarray],
    requested_layers: list[int] | None,
    requested_pca_layers: list[int] | None,
    module_name: str,
    out_dir: Path,
    args: argparse.Namespace,
    rng: np.random.Generator
) -> list[dict]:
    """Runs the pooling, metric computation, and plotting for a given set of episodes (enc or pred)."""
    if not episodes_all:
        return []

    L = episodes_all[0].shape[1]
    layers = requested_layers or np.linspace(0, L - 1, min(6, L), dtype=int).tolist()
    print(f"\n{module_name.capitalize()} layers: {layers}")

    expert_metrics:  dict[int, dict] = {}
    shuffle_metrics: dict[int, dict] = {}
    records = []

    for layer in layers:
        if layer >= L:
            print(f"  Skipping {module_name} layer {layer} (max is {L-1})")
            continue

        print(f"  Layer {layer} ...")
        eps_layer = [ep[:, layer, :] for ep in episodes_all]   # list of (T_i, D)

        exp_m = pool_metrics(eps_layer, shuffle=False, rng=rng)
        shu_m = pool_metrics(eps_layer, shuffle=True,  rng=rng)
        expert_metrics[layer]  = exp_m
        shuffle_metrics[layer] = shu_m

        for key in exp_m:
            e_mean = np.nanmean(exp_m[key])
            s_mean = np.nanmean(shu_m[key])
            print(f"    {key:15s}  expert={e_mean:.4f}  shuffled={s_mean:.4f}")
            for ep_i, (ev, sv) in enumerate(zip(exp_m[key], shu_m[key])):
                records.append({
                    "module": module_name,
                    "layer": layer, 
                    "episode": ep_i, 
                    "metric": key,
                    "expert": ev, 
                    "shuffled": sv
                })

    plot_metrics_per_layer(
        layers, expert_metrics, shuffle_metrics,
        out_dir / f"{module_name}_metrics_per_layer", args.fmt, module_name
    )

    pca_layers = requested_pca_layers or [layers[0]]
    for layer in pca_layers:
        if layer >= L: continue
        eps_layer = [ep[:, layer, :] for ep in episodes_all]
        plot_pca_comparison(
            eps_layer, layers, layer,
            out_dir / f"{module_name}_pca_comparison_layer_{layer:02d}", args.fmt,
            rng=rng, module_name=module_name
        )

    return records


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading centroid files ...")
    episodes_enc, episodes_pred = load_files(args.inputs)
    
    all_records = []

    # Process Encoder Features
    if episodes_enc:
        print(f"\n--- Processing Encoder Centroids ---")
        records = run_analysis(
            episodes_enc, args.layers, args.pca_layers, 
            module_name="encoder", out_dir=out_dir, args=args, rng=rng
        )
        all_records.extend(records)

    # Process Predictor Features
    if episodes_pred:
        print(f"\n--- Processing Predictor Centroids ---")
        records = run_analysis(
            episodes_pred, args.pred_layers, args.pred_pca_layers, 
            module_name="predictor", out_dir=out_dir, args=args, rng=rng
        )
        all_records.extend(records)

    # Compile Results
    if all_records:
        df = pd.DataFrame(all_records)
        csv_path = out_dir / "results.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n  saved → {csv_path}")
        print(f"\nDone. Outputs in {out_dir}/")
    else:
        print("\nNo valid centroids found to process.")


if __name__ == "__main__":
    main()