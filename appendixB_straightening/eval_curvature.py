#!/usr/bin/env python
"""
eval_curvature.py

Measure cosine curvature of latent trajectories produced by each predictor.

For each checkpoint and each oracle expert episode, slide a context window
through the trajectory, collect mean-pooled z_pred and Jacobian centroid
vectors at each step, then compute:

    curvature_t = 1 - cos(z_{t+1} - z_t,  z_{t+2} - z_{t+1})

Lower mean curvature = straighter predicted trajectory.

Spaces measured:
  pred_out  – predictor output embeddings (what cos1e-1 directly optimises)
  centroid  – unit-normalised Jacobian row-sum centroids (what centcos1e-1 optimises)

Usage
-----
    python eval_curvature.py \\
        --checkpoints /path/to/run_baseline /path/to/run_cos /path/to/run_cent \\
        --dataset-path $DATASET_DIR/point_maze \\
        --n-episodes 20 \\
        --output logs/eval_curvature.json
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))

from eval_predictor_mse import (
    PredictorLastFFNHook,
    encode_trajectory,
    load_episodes,
    load_model_components,
    load_run_cfg,
)


# ---------------------------------------------------------------------------
# Collect trajectory vectors
# ---------------------------------------------------------------------------

def collect_trajectory_vectors(
    components: dict, ep: dict, cfg: dict
):
    """
    Slide a context window through an episode and collect mean-pooled
    z_pred and Jacobian centroid vectors (one per window position).

    Returns (z_pred_vecs, centroid_vecs) each (N_windows, D) on CPU,
    or (None, None) if the episode is too short.
    """
    predictor = components['predictor']
    hook      = PredictorLastFFNHook(predictor)
    num_hist  = cfg['num_hist']
    T         = ep['T']

    if T <= num_hist:
        hook.remove()
        return None, None

    z = encode_trajectory(components, ep, cfg)  # (T, P, D_full)
    P = z.shape[1]

    z_pred_vecs   = []
    centroid_vecs = []

    for t in range(T - num_hist + 1):
        hook.clear()
        z_window         = z[t : t + num_hist]
        nh, P_local, D   = z_window.shape

        with torch.inference_mode(False), torch.enable_grad():
            z_in     = z_window.reshape(1, nh * P_local, D).detach().clone().requires_grad_(True)
            pred_out = predictor(z_in)          # (1, nh*P, D)

            inp      = hook.inp                 # (1, nh*P, D)
            ff_out   = hook.ff_out              # (1, nh*P, D)
            block_out = inp + ff_out

            centroid = torch.autograd.grad(
                block_out.sum(), inp,
                create_graph=False, retain_graph=False,
            )[0]                                # (1, nh*P, D)

        # Mean-pool last frame's patch tokens → (D,)
        z_pred_vecs.append(pred_out[0, -P_local:].mean(0).detach().cpu())
        centroid_vecs.append(centroid[0, -P_local:].mean(0).detach().cpu())

    hook.remove()
    return torch.stack(z_pred_vecs), torch.stack(centroid_vecs)   # (N, D)


# ---------------------------------------------------------------------------
# Curvature metric
# ---------------------------------------------------------------------------

def cosine_curvature(vecs: torch.Tensor, step_thresh: float = 1e-6) -> float:
    """
    Mean cosine curvature of a trajectory tensor (N, D).

    curvature_t = 1 - cos(v_t, v_{t+1})   where v_t = z_{t+1} - z_t

    Steps smaller than step_thresh are masked out to avoid division by
    near-zero norms.  Returns nan if fewer than 3 points or no unmasked pairs.
    """
    if vecs.shape[0] < 3:
        return float('nan')
    steps = vecs[1:] - vecs[:-1]               # (N-1, D)
    v1    = steps[:-1]                          # (N-2, D)
    v2    = steps[1:]                           # (N-2, D)
    cos   = F.cosine_similarity(v1, v2, dim=-1, eps=1e-8)
    curv  = 1.0 - cos
    if step_thresh > 0:
        mask = (v1.norm(dim=-1) > step_thresh) & (v2.norm(dim=-1) > step_thresh)
        curv = curv[mask]
    return curv.mean().item() if curv.numel() > 0 else float('nan')


# ---------------------------------------------------------------------------
# Per-checkpoint evaluation
# ---------------------------------------------------------------------------

def evaluate_curvature(
    ckpt_dir: str, episodes: list, epoch: Optional[int], device: str
) -> dict:
    cfg        = load_run_cfg(ckpt_dir)
    components = load_model_components(ckpt_dir, epoch, device)

    ep_pred_curvs  = []
    ep_cent_curvs  = []

    for ep_idx, ep in enumerate(episodes):
        z_pred_vecs, cent_vecs = collect_trajectory_vectors(components, ep, cfg)
        if z_pred_vecs is None:
            print(f'    [warn] ep {ep_idx}: too short, skipping', flush=True)
            continue

        pc = cosine_curvature(z_pred_vecs)
        # Normalise centroids to unit sphere before curvature — matches training
        cc = cosine_curvature(F.normalize(cent_vecs, dim=-1))

        ep_pred_curvs.append(pc)
        ep_cent_curvs.append(cc)
        print(
            f'    ep {ep_idx + 1}/{len(episodes)}'
            f'  pred_out={pc:.4f}'
            f'  centroid={cc:.4f}',
            flush=True,
        )

    mean_pred = float(np.nanmean(ep_pred_curvs)) if ep_pred_curvs else float('nan')
    std_pred  = float(np.nanstd(ep_pred_curvs))  if ep_pred_curvs else float('nan')
    mean_cent = float(np.nanmean(ep_cent_curvs)) if ep_cent_curvs else float('nan')
    std_cent  = float(np.nanstd(ep_cent_curvs))  if ep_cent_curvs else float('nan')

    return {
        'straighten':      cfg['straighten'],
        'mean_curvature': {'pred_out': mean_pred, 'centroid': mean_cent},
        'std_curvature':  {'pred_out': std_pred,  'centroid': std_cent},
        'episodes': [
            {'pred_out': a, 'centroid': b}
            for a, b in zip(ep_pred_curvs, ep_cent_curvs)
        ],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description='Measure cosine curvature of predictor latent trajectories.',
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
        print(f'━━━  {label}  [{ckpt_dir}]', flush=True)
        result = evaluate_curvature(ckpt_dir, episodes, args.epoch, args.device)
        s = result['straighten']
        mc = result['mean_curvature']
        print(f'     [{s}]  mean_curvature →  pred_out={mc["pred_out"]:.4f}  centroid={mc["centroid"]:.4f}\n', flush=True)
        all_results[label] = result

    print('\n=== CURVATURE SUMMARY ===')
    print(f'{"variant":<20}  {"pred_out":>18}  {"centroid":>18}')
    print('─' * 62)
    for label, res in all_results.items():
        mc = res['mean_curvature']
        sc = res.get('std_curvature', {'pred_out': float('nan'), 'centroid': float('nan')})
        print(f'{res["straighten"]:<20}  {mc["pred_out"]:>8.4f}±{sc["pred_out"]:<8.4f}  {mc["centroid"]:>8.4f}±{sc["centroid"]:<8.4f}')

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f'\nSaved → {out}')


if __name__ == '__main__':
    main()
