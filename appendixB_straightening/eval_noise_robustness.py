#!/usr/bin/env python
"""
eval_noise_robustness.py

Measure autoregressive rollout MSE when the initial observation frames are
corrupted with Gaussian pixel noise.

The frozen DINOv2 encoder maps noisy frames into slightly perturbed embeddings;
the predictor then rolls out from that noisy context.  A predictor that learned
a more regular latent geometry should degrade more gracefully.

Noise is applied in normalised image space (ImageNet normalisation) at
several σ levels:  0 (clean), 0.05, 0.1, 0.2.

Usage
-----
    python eval_noise_robustness.py \\
        --checkpoints /path/to/run_baseline /path/to/run_cos /path/to/run_cent \\
        --dataset-path $DATASET_DIR/point_maze \\
        --n-episodes 20 \\
        --output logs/eval_noise_robustness.json
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).parent))

from eval_predictor_mse import load_episodes, load_model_components, load_run_cfg
from eval_rollout_mse import rollout_episode

NOISE_LEVELS = [0.0, 0.05, 0.1, 0.2]


# ---------------------------------------------------------------------------
# Rollout with noisy initial frames
# ---------------------------------------------------------------------------

def rollout_noisy(components: dict, ep: dict, cfg: dict, sigma: float) -> Optional[list]:
    """
    Identical to rollout_episode, but adds Gaussian noise (std=sigma) to
    the pixel frames of the initial num_hist observations before encoding.
    Subsequent (autoregressive) steps use the predictor's own predictions
    and are not further corrupted.
    """
    if sigma == 0.0:
        return rollout_episode(components, ep, cfg)

    num_hist = cfg['num_hist']
    T        = ep['T']
    if T <= num_hist:
        return None

    # Corrupt only the seed frames; leave the rest of ep unchanged for goal encoding
    noisy_ep = dict(ep)
    frames   = ep['frames'].clone()                        # (T, C, H, W)
    noise    = torch.randn_like(frames[:num_hist]) * sigma
    frames[:num_hist] = frames[:num_hist] + noise
    noisy_ep['frames'] = frames

    return rollout_episode(components, noisy_ep, cfg)


# ---------------------------------------------------------------------------
# Per-checkpoint evaluation
# ---------------------------------------------------------------------------

def evaluate_noise_robustness(
    ckpt_dir: str, episodes: list, epoch: Optional[int], device: str
) -> dict:
    cfg        = load_run_cfg(ckpt_dir)
    components = load_model_components(ckpt_dir, epoch, device)

    results_by_sigma = {}

    for sigma in NOISE_LEVELS:
        auc_list   = []
        final_list = []

        for ep_idx, ep in enumerate(episodes):
            mse_curve = rollout_noisy(components, ep, cfg, sigma)
            if mse_curve is None:
                continue
            auc_list.append(float(np.mean(mse_curve)))
            final_list.append(float(mse_curve[-1]))

        results_by_sigma[sigma] = {
            'mean_auc_mse':   float(np.mean(auc_list))   if auc_list else float('nan'),
            'mean_final_mse': float(np.mean(final_list)) if final_list else float('nan'),
        }
        print(
            f'    σ={sigma:.2f}  auc={results_by_sigma[sigma]["mean_auc_mse"]:.5f}'
            f'  final={results_by_sigma[sigma]["mean_final_mse"]:.5f}',
            flush=True,
        )

    return {
        'straighten': cfg['straighten'],
        'by_sigma':   results_by_sigma,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description='Rollout MSE under Gaussian pixel noise on seed frames.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--checkpoints', nargs='+', required=True)
    p.add_argument('--dataset-path', required=True)
    p.add_argument('--n-episodes', type=int, default=20)
    p.add_argument('--epoch', type=int, default=None)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output', default=None)
    return p.parse_args()


def main():
    args = parse_args()

    frameskip = load_run_cfg(args.checkpoints[0])['frameskip']
    img_size  = load_run_cfg(args.checkpoints[0])['img_size']
    print(f'Loading {args.n_episodes} episodes (frameskip={frameskip}) ...', flush=True)
    episodes = load_episodes(args.dataset_path, args.n_episodes, img_size, frameskip, args.device)
    print(f'Loaded {len(episodes)} episodes.\n', flush=True)

    all_results = {}
    for ckpt_dir in args.checkpoints:
        label = Path(ckpt_dir).name
        print(f'━━━  {label}', flush=True)
        result = evaluate_noise_robustness(ckpt_dir, episodes, args.epoch, args.device)
        all_results[label] = result
        print()

    # Summary table
    print('\n=== NOISE ROBUSTNESS SUMMARY  (rollout AUC MSE) ===')
    header = f'{"variant":<20}' + ''.join(f'  σ={s:.2f}' for s in NOISE_LEVELS)
    print(header)
    print('─' * len(header))
    for label, res in all_results.items():
        row = f'{res["straighten"]:<20}'
        for sigma in NOISE_LEVELS:
            v = res['by_sigma'].get(sigma, {}).get('mean_auc_mse', float('nan'))
            row += f'  {v:7.5f}'
        print(row)

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        serialisable = {
            label: {'straighten': res['straighten'], 'by_sigma': {str(k): v for k, v in res['by_sigma'].items()}}
            for label, res in all_results.items()
        }
        with open(out, 'w') as f:
            json.dump(serialisable, f, indent=2)
        print(f'\nSaved → {out}')


if __name__ == '__main__':
    main()
