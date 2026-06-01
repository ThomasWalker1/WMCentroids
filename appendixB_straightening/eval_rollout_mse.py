#!/usr/bin/env python
"""
eval_rollout_mse.py

Autoregressive rollout evaluation for VWorldModel checkpoints on point_maze.

Encodes the first num_hist ground-truth frames as context, then predicts
forward step-by-step using oracle expert actions (replacing only the action
embedding at each predicted step; visual and proprio embeddings are fully
autoregressive).  Measures MSE between each predicted visual embedding and
the goal (last frame's ground-truth visual encoding, mean-pooled over patches).

Unlike eval_predictor_mse.py — which feeds ground-truth context at every step —
this script tests actual prediction quality under compounding autoregressive
errors, matching how the model is used at inference time (VWorldModel.rollout).

Usage
-----
    cd /path/to/centroids_straightening
    python eval_rollout_mse.py \\
        --checkpoints /path/to/run_baseline /path/to/run_emb /path/to/run_cent \\
        --dataset-path $DATASET_DIR/point_maze \\
        --n-episodes 5 \\
        --device cuda \\
        --output logs/eval_rollout_mse.json
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

from eval_predictor_mse import (
    encode_trajectory,
    load_episodes,
    load_model_components,
    load_run_cfg,
)


# ---------------------------------------------------------------------------
# Autoregressive rollout
# ---------------------------------------------------------------------------

def rollout_episode(
    components: dict,
    ep: dict,
    cfg: dict,
) -> Optional[list]:
    """
    Roll out the predictor autoregressively from the first num_hist frames.

    Mirrors VWorldModel.rollout: at each step the last predicted frame is
    appended to context after its action embedding is replaced with the oracle
    expert action.  Visual and proprio embeddings are entirely predicted.

    Returns a list[float] of length T - num_hist: per-step MSE between the
    predicted visual embedding and the goal visual embedding (ground-truth
    encoding of the last frame, mean-pooled over patches).
    Returns None if T <= num_hist.
    """
    encoder         = components['encoder']
    predictor       = components['predictor']
    action_encoder  = components['action_encoder']
    proprio_encoder = components['proprio_encoder']

    num_hist           = cfg['num_hist']
    concat_dim         = cfg['concat_dim']
    num_action_repeat  = cfg['num_action_repeat']
    num_proprio_repeat = cfg['num_proprio_repeat']

    T = ep['T']
    if T <= num_hist:
        return None

    # Ground-truth encoding of the full trajectory — provides the goal embedding
    z_full = encode_trajectory(components, ep, cfg)   # (T, P, D_full)
    P, D_full = z_full.shape[1], z_full.shape[2]

    D_act_total  = action_encoder.emb_dim  * num_action_repeat
    D_prop_total = proprio_encoder.emb_dim * num_proprio_repeat
    D_enc        = D_full - D_act_total - D_prop_total  # visual-only channels

    def visual_mean(z_frame: torch.Tensor) -> torch.Tensor:
        """Mean-pool visual patch tokens from a (P, D_full) frame embedding."""
        if concat_dim == 1:
            return z_frame[:, :D_enc].mean(dim=0)   # (D_enc,)
        else:
            # concat_dim=0: proprio token is [-2], action token is [-1]
            return z_frame[:-2, :].mean(dim=0)

    goal_visual = visual_mean(z_full[-1])            # (D_enc,) on device

    # --- autoregressive rollout (sliding-window context, length num_hist) ---
    z_hist = z_full[:num_hist].clone()               # (num_hist, P, D_full)
    mse_curve = []

    for t in range(T - num_hist):
        # 1. Predict next frame from current context
        z_in  = z_hist.reshape(1, num_hist * P, D_full)
        with torch.no_grad():
            z_out = predictor(z_in)                  # (1, num_hist*P, D_full)
        z_out  = z_out.reshape(num_hist, P, D_full)
        z_next = z_out[-1:].clone()                  # (1, P, D_full)

        # 2. Replace action embedding with oracle expert action at step t+num_hist
        #    Mirrors VWorldModel.replace_actions_from_z
        act_t   = ep['actions'][t + num_hist].unsqueeze(0).unsqueeze(0)  # (1, 1, fs*A)
        with torch.no_grad():
            act_emb = action_encoder(act_t)          # (1, 1, D_act_out)
        if concat_dim == 1:
            act_rep = act_emb.expand(-1, P, -1).repeat(1, 1, num_action_repeat)
            z_next[:, :, -D_act_total:] = act_rep   # (1, P, D_act_total)
        else:
            z_next[:, -1, :] = act_emb.squeeze(1)   # replace action token

        # 3. MSE between predicted visual and goal visual
        mse_curve.append(((visual_mean(z_next[0]) - goal_visual) ** 2).mean().item())

        # 4. Slide context window
        z_hist = torch.cat([z_hist[1:], z_next], dim=0)  # (num_hist, P, D_full)

    return mse_curve


# ---------------------------------------------------------------------------
# Per-checkpoint evaluation
# ---------------------------------------------------------------------------

def evaluate_checkpoint_rollout(
    ckpt_dir: str,
    episodes: list,
    epoch: Optional[int],
    device: str,
) -> dict:
    cfg        = load_run_cfg(ckpt_dir)
    components = load_model_components(ckpt_dir, epoch, device)
    num_hist   = cfg['num_hist']

    ep_results = []
    for ep_idx, ep in enumerate(episodes):
        mse_curve = rollout_episode(components, ep, cfg)
        if mse_curve is None:
            print(f'    [warn] ep {ep_idx}: T={ep["T"]} <= num_hist={num_hist}, skipping',
                  flush=True)
            continue

        print(
            f'    ep {ep_idx + 1}/{len(episodes)}'
            f'  steps={len(mse_curve)}'
            f'  final_mse={mse_curve[-1]:.5f}'
            f'  mean_mse={float(np.mean(mse_curve)):.5f}',
            flush=True,
        )
        ep_results.append({'mse_curve': mse_curve, 'n_steps': len(mse_curve)})

    if not ep_results:
        return {
            'straighten':     cfg['straighten'],
            'episodes':       [],
            'mean_final_mse': float('nan'),
            'mean_auc_mse':   float('nan'),
        }

    finals = [r['mse_curve'][-1] for r in ep_results]
    aucs   = [float(np.mean(r['mse_curve'])) for r in ep_results]

    return {
        'straighten':     cfg['straighten'],
        'episodes':       ep_results,
        'mean_final_mse': float(np.mean(finals)),
        'std_final_mse':  float(np.std(finals)),
        'mean_auc_mse':   float(np.mean(aucs)),
        'std_auc_mse':    float(np.std(aucs)),
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_results_table(all_results: dict):
    lw    = 52
    col_w = 18
    for title, mean_key, std_key in [
        ('Final MSE  (last rollout step ↓ = reaches goal representation)', 'mean_final_mse', 'std_final_mse'),
        ('Mean MSE across rollout  (AUC ↓ = consistently goal-directed)',   'mean_auc_mse',  'std_auc_mse'),
    ]:
        sep = '─' * (lw + col_w)
        print()
        print(sep)
        print(title)
        print(f'{"Checkpoint":<{lw}}  {"value":>{col_w - 2}}')
        print(sep)
        for label, res in all_results.items():
            v  = res[mean_key]
            sd = res.get(std_key, float('nan'))
            if not np.isnan(v):
                s = f'{v:.6f} ± {sd:.6f}'
            else:
                s = '     n/a'
            print(f'{label:<{lw}}  {s:>{col_w + 10}}')
    print()
    print('Metric: MSE between predicted visual embedding (mean over patches) and')
    print('        goal visual embedding (last ground-truth frame, same mean-pool).')
    print('Oracle expert actions are injected at each step; visual/proprio are')
    print('fully autoregressive (predicted, not ground-truth).')


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description='Autoregressive rollout MSE-to-goal for VWorldModel variants.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--checkpoints', nargs='+', required=True,
                   help='Run directories (each containing checkpoints/model_latest.pth).')
    p.add_argument('--dataset-path', required=True,
                   help='Path to the point_maze dataset directory.')
    p.add_argument('--n-episodes', type=int, default=5)
    p.add_argument('--epoch', type=int, default=None,
                   help='Checkpoint epoch to load (default: model_latest.pth).')
    p.add_argument('--img-size', type=int, default=224)
    p.add_argument('--frameskip', type=int, default=None,
                   help='Frame subsampling interval (default: read from run config).')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output', default=None,
                   help='Save full results to this JSON file.')
    return p.parse_args()


def main():
    args = parse_args()

    print(f'device     : {args.device}')
    print(f'dataset    : {args.dataset_path!r}')
    print(f'n_episodes : {args.n_episodes}')
    print(f'epoch      : {args.epoch or "latest"}')
    print()

    frameskip = args.frameskip
    if frameskip is None:
        frameskip = load_run_cfg(args.checkpoints[0])['frameskip']
    print(f'Loading episodes (frameskip={frameskip}) ...')
    episodes = load_episodes(
        args.dataset_path, args.n_episodes, args.img_size, frameskip, args.device,
    )
    print(f'Loaded {len(episodes)} episodes.\n')

    all_results: dict = {}

    for ckpt_dir in args.checkpoints:
        label = Path(ckpt_dir).name
        print(f'━━━  {label}')
        print(f'     {ckpt_dir}')
        try:
            result = evaluate_checkpoint_rollout(ckpt_dir, episodes, args.epoch, args.device)
        except (FileNotFoundError, KeyError) as e:
            print(f'     ERROR: {e}\n')
            continue
        s = result['straighten']
        print(
            f'     [{s}]  final_mse={result["mean_final_mse"]:.4f}'
            f'  auc_mse={result["mean_auc_mse"]:.4f}'
        )
        print()
        all_results[label] = result

    if not all_results:
        print('No results — check checkpoint paths.')
        return

    print_results_table(all_results)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        serialisable = {}
        for label, res in all_results.items():
            serialisable[label] = {
                'straighten':     res['straighten'],
                'mean_final_mse': res['mean_final_mse'],
                'std_final_mse':  res.get('std_final_mse', float('nan')),
                'mean_auc_mse':   res['mean_auc_mse'],
                'std_auc_mse':    res.get('std_auc_mse', float('nan')),
                'episodes': [
                    {'n_steps': ep['n_steps'], 'mse_curve': ep['mse_curve']}
                    for ep in res['episodes']
                ],
            }
        with open(out_path, 'w') as f:
            json.dump(serialisable, f, indent=2)
        print(f'Results saved → {out_path}')


if __name__ == '__main__':
    main()
