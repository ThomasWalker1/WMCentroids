"""
Experiment 1 (Activation Baseline): Encoder ↔ Predictor Alignment

Activation-based baseline for exp1_alignment.py.  Instead of LCH centroids,
we use the raw MLP-block input activations as representations:

  encoder:   activations[:, l, 0, :]        — CLS-token activation at layer l
  predictor: predictor_activations[:, m, :] — last-token activation at layer m

The same ridge-regression alignment procedure is applied:

    pred_activation[t, m, :]  →  enc_activation[t+1, l, :]

using cross-validated RidgeCV on PCA-compressed representations.

Outputs (in --output dir)
-------------------------
  r2_heatmap.pdf          — (enc_layers × pred_layers) R² heatmap
  r2_best_pred_layer.pdf  — for each enc layer, best pred layer R² vs. null
  results.csv             — full (enc_layer, pred_layer, r2, r2_null) table
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.exp1_alignment import compute_r2, plot_heatmap, plot_best_layer

import pandas as pd


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_files(paths: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """
    Load encoder (CLS-token) and predictor activations from .pt files.

    Returns
    -------
    enc  : (N, L_enc, D)
    pred : (N, L_pred, D)
    """
    enc_list, pred_list = [], []
    for p in paths:
        data = torch.load(p, map_location='cpu', weights_only=False)
        if not isinstance(data, dict) or 'activations' not in data:
            print(f'  skip {p}: missing "activations" key')
            continue
        if 'predictor_activations' not in data:
            print(f'  skip {p}: missing "predictor_activations" — run without --no-predictor')
            continue

        # activations: (T, L, S, D) — take CLS token (index 0)
        enc = data['activations'][:, :, 0, :].float().numpy()   # (T, L, D)
        pred = data['predictor_activations'].float().numpy()     # (T, L_pred, D)

        T = min(enc.shape[0], pred.shape[0])
        enc_list.append(enc[:T])
        pred_list.append(pred[:T])
        print(f'  {p}: T={T}, enc({enc.shape[1]},{enc.shape[2]}), pred({pred.shape[1]},{pred.shape[2]})')

    if not enc_list:
        raise RuntimeError('No valid .pt files found.')
    return np.concatenate(enc_list, axis=0), np.concatenate(pred_list, axis=0)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description='Encoder ↔ Predictor activation alignment via cross-validated ridge regression.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('inputs', nargs='+', metavar='FILE.pt',
                   help='.pt files produced by compute_activations.py')
    p.add_argument('--output', default='exp1_alignment_activations',
                   help='Output directory')
    p.add_argument('--n-pca', type=int, default=32)
    p.add_argument('--cv', type=int, default=5)
    p.add_argument('--enc-layers', nargs='+', type=int, default=None)
    p.add_argument('--pred-layers', nargs='+', type=int, default=None)
    p.add_argument('--fmt', default='pdf', choices=['pdf', 'png', 'svg'])
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print('Loading activation files ...')
    enc, pred = load_files(args.inputs)
    N, L_enc, D_enc = enc.shape
    _, L_pred, D_pred = pred.shape
    print(f'Total frames: {N}  |  enc layers: {L_enc} D={D_enc}  |  pred layers: {L_pred} D={D_pred}')

    pred_x = pred[:-1]
    enc_y  = enc[1:]

    enc_layers  = args.enc_layers  or list(range(L_enc))
    pred_layers = args.pred_layers or list(range(L_pred))

    print(f'Evaluating {len(enc_layers)} enc layers × {len(pred_layers)} pred layers ...')

    rng = np.random.default_rng(0)
    r2_matrix  = np.full((len(enc_layers), len(pred_layers)), np.nan)
    null_scores = []
    records = []

    for i, el in enumerate(enc_layers):
        for j, pl in enumerate(pred_layers):
            r2 = compute_r2(pred_x[:, pl, :], enc_y[:, el, :],
                            n_pca=args.n_pca, cv=args.cv)
            r2_null = compute_r2(pred_x[:, pl, :], enc_y[:, el, :],
                                 n_pca=args.n_pca, cv=args.cv,
                                 shuffle_null=True, rng=rng)
            r2_matrix[i, j] = r2
            null_scores.append(r2_null)
            records.append({'enc_layer': el, 'pred_layer': pl,
                            'r2': r2, 'r2_null': r2_null})
            print(f'  enc_L{el:02d} ← pred_L{pl:02d}:  R²={r2:.4f}  null={r2_null:.4f}')

    mean_null = float(np.nanmean(null_scores))

    df = pd.DataFrame(records)
    csv_path = out_dir / 'results.csv'
    df.to_csv(csv_path, index=False)
    print(f'  saved → {csv_path}')

    plot_heatmap(r2_matrix, mean_null, out_dir / 'r2_heatmap', args.fmt)
    plot_best_layer(r2_matrix, mean_null, out_dir / 'r2_best_pred_layer', args.fmt)

    print(f'\nDone. Outputs in {out_dir}/')


if __name__ == '__main__':
    main()
