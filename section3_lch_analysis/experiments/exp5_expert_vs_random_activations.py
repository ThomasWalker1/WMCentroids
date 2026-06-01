"""
Experiment 5 (Activation Baseline): Expert vs. Frame-Shuffled Activation Structure

Activation-based baseline for exp5_expert_vs_random.py.  Instead of LCH centroids,
we use the raw MLP-block input activations:

  encoder:   activations[:, l, 0, :]        — CLS-token activation at layer l
  predictor: predictor_activations[:, m, :] — last-token activation at layer m

The same path-geometry metrics are computed (pca_var12, path_length, end_to_end,
straightness, autocorr, pca_entropy) for expert and frame-shuffled sequences.
Metrics are computed per episode and then averaged across episodes.

Outputs (in --output dir)
-------------------------
  [module]_metrics_per_layer.pdf  — side-by-side bars for each metric
  [module]_pca_comparison.pdf     — PCA scatter (expert vs. shuffled) for selected layers
  results.csv                     — full table: module, layer, condition, metric means
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.exp5_expert_vs_random import (
    compute_metrics,
    pool_metrics,
    plot_metrics_per_layer,
    plot_pca_comparison,
    METRIC_LABELS,
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_files(paths: list[str]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Load per-episode CLS-token encoder activations and last-token predictor
    activations from .pt files produced by compute_activations.py.

    Returns
    -------
    episodes_enc  : list of (T_i, L, D)
    episodes_pred : list of (T_i, L_pred, D)
    """
    episodes_enc, episodes_pred = [], []
    for p in paths:
        data = torch.load(p, map_location='cpu', weights_only=False)
        if not isinstance(data, dict):
            print(f'  skip {p}: unexpected format')
            continue

        enc_raw = data.get('activations')
        if enc_raw is not None:
            enc = enc_raw[:, :, 0, :].float().numpy()   # CLS token: (T, L, D)
            episodes_enc.append(enc)

        pred_raw = data.get('predictor_activations')
        if pred_raw is not None:
            pred = pred_raw.float().numpy()              # (T, L_pred, D)
            episodes_pred.append(pred)

        print(f'  {p}:')
        if enc_raw is not None:
            print(f'    Encoder:   T={enc.shape[0]}, L={enc.shape[1]}, D={enc.shape[2]}')
        if pred_raw is not None:
            print(f'    Predictor: T={pred.shape[0]}, L={pred.shape[1]}, D={pred.shape[2]}')

    return episodes_enc, episodes_pred


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def run_analysis(
    episodes_all: list[np.ndarray],
    requested_layers: list[int] | None,
    requested_pca_layers: list[int] | None,
    module_name: str,
    out_dir: Path,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> list[dict]:
    if not episodes_all:
        return []

    L = episodes_all[0].shape[1]
    layers = requested_layers or np.linspace(0, L - 1, min(6, L), dtype=int).tolist()
    print(f'\n{module_name.capitalize()} layers: {layers}')

    expert_metrics:  dict[int, dict] = {}
    shuffle_metrics: dict[int, dict] = {}
    records = []

    for layer in layers:
        if layer >= L:
            print(f'  Skipping {module_name} layer {layer} (max is {L-1})')
            continue

        print(f'  Layer {layer} ...')
        eps_layer = [ep[:, layer, :] for ep in episodes_all]

        exp_m = pool_metrics(eps_layer, shuffle=False, rng=rng)
        shu_m = pool_metrics(eps_layer, shuffle=True,  rng=rng)
        expert_metrics[layer]  = exp_m
        shuffle_metrics[layer] = shu_m

        for key in exp_m:
            e_mean = np.nanmean(exp_m[key])
            s_mean = np.nanmean(shu_m[key])
            print(f'    {key:15s}  expert={e_mean:.4f}  shuffled={s_mean:.4f}')
            records.append({
                'module': module_name,
                'layer': layer,
                'condition': 'expert',
                **{k: np.nanmean(exp_m[k]) for k in exp_m},
            })
            records.append({
                'module': module_name,
                'layer': layer,
                'condition': 'shuffled',
                **{k: np.nanmean(shu_m[k]) for k in shu_m},
            })

    plot_metrics_per_layer(
        layers, expert_metrics, shuffle_metrics,
        out_dir / f'{module_name}_metrics_per_layer', args.fmt, module_name
    )

    pca_layers = requested_pca_layers or [layers[0]]
    for layer in pca_layers:
        if layer >= L:
            continue
        eps_layer = [ep[:, layer, :] for ep in episodes_all]
        plot_pca_comparison(
            eps_layer, layers, layer,
            out_dir / f'{module_name}_pca_comparison_layer_{layer:02d}', args.fmt,
            rng=rng, module_name=module_name,
        )

    # deduplicate: pool_metrics generates one row per condition per layer,
    # but we append expert then shuffled for each key — deduplicate here
    seen = set()
    unique_records = []
    for r in records:
        key = (r['module'], r['layer'], r['condition'])
        if key not in seen:
            seen.add(key)
            unique_records.append(r)
    return unique_records


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description='Compare expert vs. frame-shuffled activation path structure.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('inputs', nargs='+', metavar='FILE.pt',
                   help='.pt activation files (one per episode)')
    p.add_argument('--output', default='exp5_expert_vs_random_activations',
                   help='Output directory')
    p.add_argument('--layers', nargs='+', type=int, default=None)
    p.add_argument('--pca-layers', nargs='+', type=int, default=None)
    p.add_argument('--pred-layers', nargs='+', type=int, default=None)
    p.add_argument('--pred-pca-layers', nargs='+', type=int, default=None)
    p.add_argument('--fmt', default='pdf', choices=['pdf', 'png', 'svg'])
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print('Loading activation files ...')
    episodes_enc, episodes_pred = load_files(args.inputs)

    all_records = []

    if episodes_enc:
        print('\n--- Processing Encoder Activations ---')
        records = run_analysis(
            episodes_enc, args.layers, args.pca_layers,
            module_name='encoder', out_dir=out_dir, args=args, rng=rng,
        )
        all_records.extend(records)

    if episodes_pred:
        print('\n--- Processing Predictor Activations ---')
        records = run_analysis(
            episodes_pred, args.pred_layers, args.pred_pca_layers,
            module_name='predictor', out_dir=out_dir, args=args, rng=rng,
        )
        all_records.extend(records)

    if all_records:
        df = pd.DataFrame(all_records)
        # keep canonical column order
        metric_cols = ['pca_var12', 'path_length', 'end_to_end',
                       'straightness', 'autocorr', 'pca_entropy']
        cols = ['module', 'layer', 'condition'] + [c for c in metric_cols if c in df.columns]
        df = df[cols].drop_duplicates()
        csv_path = out_dir / 'results.csv'
        df.to_csv(csv_path, index=False)
        print(f'\n  saved → {csv_path}')
        print(f'\nDone. Outputs in {out_dir}/')
    else:
        print('\nNo valid activations found to process.')


if __name__ == '__main__':
    main()
