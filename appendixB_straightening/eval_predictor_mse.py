#!/usr/bin/env python
"""
eval_predictor_mse.py

Load an expert trajectory and, for each of three checkpoints, capture three
quantities from the predictor's last FeedForward (MLP) block at every step:

    inp       - input activations to the last FeedForward block
                (hidden state after the last attention residual)
    centroid  - Jacobian row-sum  ∇_{inp} sum(inp + ff(inp))
                same definition as DinoV2MLPCentroidHook, adapted for the
                ViTPredictor Transformer
    pred_out  - final output embeddings of the predictor

For each quantity a (D,) vector is formed by mean-pooling the last frame's
patch tokens.  MSE to the corresponding goal representation (= values at the
last window of the expert trajectory) is computed at every step, producing an
"MSE-to-goal" curve.  Lower / faster decay = the representation space is more
goal-informative.

Usage
-----
    python eval_predictor_mse.py \\
        --checkpoints /path/to/run_baseline /path/to/run_emb /path/to/run_cent \\
        --dataset-path $DATASET_DIR/point_maze \\
        --n-episodes 5 \\
        --device cuda \\
        --output results.json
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

from eval_centroid_autocorr import build_transform   # reuse normalisation helper


# ---------------------------------------------------------------------------
# Hook: last FeedForward block of ViTPredictor
# ---------------------------------------------------------------------------

class PredictorLastFFNHook:
    """
    Hooks the last FeedForward block in a ViTPredictor's Transformer.

    Boundaries (matching Transformer.forward):
        input  - hidden state entering ff  (after the last attention residual)
        output - ff(inp)                   (before the residual is added back)

    Full block output with residual: inp + ff(inp).
    Centroid: ∇_{inp} sum(inp + ff(inp)).
    """

    def __init__(self, predictor):
        # layers[-1] is a ModuleList [Attention, FeedForward]
        last_ff = predictor.transformer.layers[-1][1]
        self._captured: dict = {}
        self._hooks = [
            last_ff.register_forward_pre_hook(
                lambda m, args: self._captured.update(inp=args[0])
            ),
            last_ff.register_forward_hook(
                lambda m, args, out: self._captured.update(ff_out=out)
            ),
        ]

    @property
    def inp(self) -> torch.Tensor:
        return self._captured['inp']

    @property
    def ff_out(self) -> torch.Tensor:
        return self._captured['ff_out']

    def clear(self):
        self._captured.clear()

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


# ---------------------------------------------------------------------------
# Checkpoint / config loading
# ---------------------------------------------------------------------------

def load_model_components(ckpt_dir: str, epoch: Optional[int],
                           device: str) -> dict:
    """
    Load encoder, predictor, action_encoder, proprio_encoder from a run
    directory.  Returns a dict of modules, all on `device` and in eval mode.
    """
    ckpt_dir = Path(ckpt_dir)
    fname    = f'model_{epoch}.pth' if epoch is not None else 'model_latest.pth'
    ckpt_file = ckpt_dir / 'checkpoints' / fname

    if not ckpt_file.exists():
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_file}')

    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)

    def unwrap(v):
        return v.module if hasattr(v, 'module') else v

    required = ['encoder', 'predictor', 'action_encoder', 'proprio_encoder']
    missing  = [k for k in required if k not in ckpt]
    if missing:
        raise KeyError(f'Missing keys in checkpoint: {missing}')

    return {k: unwrap(ckpt[k]).to(device).eval() for k in required}


def load_run_cfg(ckpt_dir: str) -> dict:
    """
    Read training hyperparameters from .hydra/config.yaml in the run dir.
    Falls back to train.yaml defaults when the file is absent.
    """
    from omegaconf import OmegaConf
    cfg_path = Path(ckpt_dir) / '.hydra' / 'config.yaml'
    defaults = dict(num_hist=3, concat_dim=1, num_action_repeat=1,
                    num_proprio_repeat=1, img_size=224, frameskip=5,
                    straighten='False')
    if not cfg_path.exists():
        print(f'  [warn] .hydra/config.yaml not found in {ckpt_dir}; using defaults')
        return defaults
    cfg = OmegaConf.load(cfg_path)
    return dict(
        num_hist           = int(cfg.get('num_hist',           defaults['num_hist'])),
        concat_dim         = int(cfg.get('concat_dim',         defaults['concat_dim'])),
        num_action_repeat  = int(cfg.get('num_action_repeat',  defaults['num_action_repeat'])),
        num_proprio_repeat = int(cfg.get('num_proprio_repeat', defaults['num_proprio_repeat'])),
        img_size           = int(cfg.get('img_size',           defaults['img_size'])),
        frameskip          = int(cfg.get('frameskip',          defaults['frameskip'])),
        straighten         = str(cfg.training.get('straighten', defaults['straighten'])),
    )


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_episodes(data_path: str, n_episodes: int, img_size: int,
                  frameskip: int, device: str) -> list:
    """
    Load point_maze expert episodes with frameskip subsampling.

    Returns a list of dicts:
        frames:   (T, C, H, W)           normalised float tensor
        actions:  (T, frameskip * A)     normalised, stacked as in TrajSlicerDataset
        proprios: (T, S)                 normalised float tensor (== states)
        T:        int                    effective length (complete chunks only)
    """
    from datasets.point_maze_dset import PointMazeDataset

    import os
    hdf5_path = os.path.join(data_path, "obses", "obses.h5")
    use_hdf5 = os.path.exists(hdf5_path)
    dset = PointMazeDataset(
        data_path=data_path,
        normalize_action=True,        # match training normalisation
        use_preprocessed=False,
        use_frame_files=False,
        use_hdf5=use_hdf5,
        transform=build_transform(img_size),
    )

    n = min(n_episodes, len(dset))
    episodes = []
    for i in range(n):
        T_full  = int(dset.get_seq_length(i))
        # Only complete chunks of frameskip steps, matching TrajSlicerDataset
        T_eff   = T_full // frameskip
        if T_eff < 1:
            continue
        frame_indices = [k * frameskip for k in range(T_eff)]
        obs, _, _, _ = dset.get_frames(i, frame_indices)
        # Concatenate frameskip consecutive actions per step — matches
        # TrajSlicerDataset: act = rearrange(act, "(n f) d -> n (f d)", n=num_frames)
        raw_acts = dset.actions[i, : T_eff * frameskip]          # (T_eff * fs, A)
        act = raw_acts.reshape(T_eff, frameskip * raw_acts.shape[-1])  # (T_eff, fs*A)
        episodes.append({
            'frames':   obs['visual'].to(device),    # (T_eff, C, H, W)
            'proprios': obs['proprio'].to(device),   # (T_eff, S)
            'actions':  act.to(device),              # (T_eff, frameskip*A)
            'T':        T_eff,
        })
        if (i + 1) % 5 == 0 or (i + 1) == n:
            print(f'  {i + 1}/{n} episodes loaded', flush=True)

    return episodes


# ---------------------------------------------------------------------------
# Trajectory encoding
# ---------------------------------------------------------------------------

@torch.no_grad()
def encode_trajectory(components: dict, ep: dict, cfg: dict) -> torch.Tensor:
    """
    Encode a full episode into the combined embedding used as predictor input.

    Mirrors VWorldModel.encode exactly:
      - resizes frames to encoder_image_size before the backbone
      - tiles proprio / action embeddings across patches (concat_dim=1)
        or appends them as extra tokens (concat_dim=0)

    Returns z: (T, P, D_full) on the same device as the components.
    """
    encoder         = components['encoder']
    action_encoder  = components['action_encoder']
    proprio_encoder = components['proprio_encoder']

    frames   = ep['frames']    # (T, C, H, W)
    actions  = ep['actions']   # (T, A)
    proprios = ep['proprios']  # (T, S)

    # Resize to the same size used during training
    img_size          = cfg['img_size']
    encoder_image_size = (img_size // 16) * encoder.patch_size   # e.g. 14*14=196
    enc_transform     = transforms.Resize(encoder_image_size)

    visual_embs = encoder(enc_transform(frames))               # (T, P, D_enc)

    # ProprioceptiveEmbedding / action encoder expect (B, T, in_dim)
    act_embs  = action_encoder(actions.unsqueeze(0)).squeeze(0)    # (T, D_act)
    prop_embs = proprio_encoder(proprios.unsqueeze(0)).squeeze(0)  # (T, D_prop)

    P                  = visual_embs.shape[1]
    concat_dim         = cfg['concat_dim']
    num_action_repeat  = cfg['num_action_repeat']
    num_proprio_repeat = cfg['num_proprio_repeat']

    if concat_dim == 1:
        prop_rep = prop_embs.unsqueeze(1).expand(-1, P, -1).repeat(1, 1, num_proprio_repeat)
        act_rep  = act_embs.unsqueeze(1).expand(-1, P, -1).repeat(1, 1, num_action_repeat)
        z = torch.cat([visual_embs, prop_rep, act_rep], dim=-1)   # (T, P, D_full)
    else:  # concat_dim == 0
        z = torch.cat([visual_embs,
                        prop_embs.unsqueeze(1),
                        act_embs.unsqueeze(1)], dim=1)            # (T, P+2, D_enc)

    return z


# ---------------------------------------------------------------------------
# Per-window feature extraction
# ---------------------------------------------------------------------------

def extract_window_features(predictor, hook: PredictorLastFFNHook,
                             z_window: torch.Tensor) -> dict:
    """
    Run the predictor on one context window and return three (D,) feature
    vectors from the last FeedForward block, mean-pooled over the last
    frame's patch tokens.

    Args:
        predictor: ViTPredictor in eval mode
        hook:      PredictorLastFFNHook registered on predictor
        z_window:  (num_hist, P, D) combined embeddings for this window

    Returns dict with keys 'inp', 'centroid', 'pred_out', each (D,) on CPU.
    """
    hook.clear()
    num_hist, P, D = z_window.shape

    # inference_mode(False) + enable_grad() are both required so that
    # intermediate activations carry grad_fn for the Jacobian computation.
    with torch.inference_mode(False), torch.enable_grad():
        # Detach from outer graph; make leaf so ∇_{z_in} is defined.
        z_in = z_window.reshape(1, num_hist * P, D).detach().clone().requires_grad_(True)

        pred_out_tensor = predictor(z_in)        # (1, num_hist*P, D) – hooks fire

        inp    = hook.inp                        # (1, num_hist*P, D)
        ff_out = hook.ff_out                     # (1, num_hist*P, D)  pre-residual

        # Full last-block output (including the residual connection)
        block_out = inp + ff_out                 # (1, num_hist*P, D)

        # Centroid: ∇_{inp} sum(block_out)  — create_graph=False, eval only
        centroid = torch.autograd.grad(
            outputs=block_out.sum(),
            inputs=inp,
            create_graph=False,
            retain_graph=False,
        )[0]                                     # (1, num_hist*P, D)

    # Mean-pool the last frame's patch tokens → (D,)
    def last_frame_mean(x: torch.Tensor) -> torch.Tensor:
        return x[0, -P:].mean(dim=0).detach().cpu()

    return {
        'inp':      last_frame_mean(inp),
        'centroid': last_frame_mean(centroid),
        'pred_out': last_frame_mean(pred_out_tensor),
    }


# ---------------------------------------------------------------------------
# MSE-to-goal trajectory
# ---------------------------------------------------------------------------

def mse_to_goal_trajectory(all_features: list) -> dict:
    """
    Compute per-step MSE to the goal (= last window's features).

    Returns dict  feature_name → list[float] of length len(all_features).
    The last entry will always be 0 (goal compared to itself).
    """
    goal = all_features[-1]
    mse: dict = {k: [] for k in goal}
    for feat in all_features:
        for k, g in goal.items():
            mse[k].append(((feat[k] - g) ** 2).mean().item())
    return mse


# ---------------------------------------------------------------------------
# Per-checkpoint evaluation
# ---------------------------------------------------------------------------

def evaluate_checkpoint(ckpt_dir: str, episodes: list,
                         epoch: Optional[int], device: str) -> dict:
    """
    Full evaluation for one checkpoint over all episodes.

    Returns:
        straighten:     str   – training mode label
        episodes:       list  – per-episode dicts with 'mse_traj', 'n_windows'
        mean_final_mse: dict  – feature → float, MSE at the penultimate step
        mean_auc_mse:   dict  – feature → float, mean MSE over all steps
    """
    cfg        = load_run_cfg(ckpt_dir)
    components = load_model_components(ckpt_dir, epoch, device)
    predictor  = components['predictor']
    hook       = PredictorLastFFNHook(predictor)
    num_hist   = cfg['num_hist']

    ep_results = []

    for ep_idx, ep in enumerate(episodes):
        T = ep['T']
        if T <= num_hist:
            print(f'    [warn] ep {ep_idx}: T={T} <= num_hist={num_hist}, skipping')
            continue

        z = encode_trajectory(components, ep, cfg)   # (T, P, D_full)
        P = z.shape[1]

        all_features = []
        for t in range(T - num_hist + 1):
            feats = extract_window_features(predictor, hook, z[t : t + num_hist])
            all_features.append(feats)

        mse_traj = mse_to_goal_trajectory(all_features)   # each list has len T-num_hist+1

        # Report one-step-before-goal MSE (index -2) since index -1 is always 0
        print(
            f'    ep {ep_idx + 1}/{len(episodes)}'
            f'  windows={len(all_features)}'
            f'  penultimate-step →'
            f'  inp={mse_traj["inp"][-2]:.5f}'
            f'  centroid={mse_traj["centroid"][-2]:.5f}'
            f'  pred_out={mse_traj["pred_out"][-2]:.5f}',
            flush=True,
        )
        ep_results.append({'mse_traj': mse_traj, 'n_windows': len(all_features)})

    hook.remove()

    if not ep_results:
        return {'straighten': cfg['straighten'], 'episodes': [],
                'mean_final_mse': {}, 'mean_auc_mse': {}}

    keys = ['inp', 'centroid', 'pred_out']
    # penultimate step (-2 index) as "final" — the last step is always MSE=0
    mean_final = {k: float(np.mean([r['mse_traj'][k][-2] for r in ep_results]))
                  for k in keys}
    # mean over all steps except the trivial last one
    mean_auc   = {k: float(np.mean([np.mean(r['mse_traj'][k][:-1]) for r in ep_results]))
                  for k in keys}

    return {
        'straighten':     cfg['straighten'],
        'episodes':       ep_results,
        'mean_final_mse': mean_final,
        'mean_auc_mse':   mean_auc,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_results_table(all_results: dict):
    keys    = ['inp', 'centroid', 'pred_out']
    lw      = 52   # label column width
    col_w   = 18

    for title, getter in [
        ('MSE at penultimate step   (↓ closer to goal)', 'mean_final_mse'),
        ('Mean MSE across trajectory  (↓ better overall)', 'mean_auc_mse'),
    ]:
        header = ''.join(f'{k:>{col_w}}' for k in keys)
        sep    = '─' * (lw + col_w * len(keys))
        print()
        print(sep)
        print(title)
        print(f'{"Checkpoint":<{lw}}' + header)
        print(sep)
        for label, res in all_results.items():
            d    = res[getter]
            row  = f'{label:<{lw}}'
            row += ''.join(f'{d[k]:>{col_w}.6f}' for k in keys)
            print(row)

    print()
    print('Columns: inp = last-FFN input activations | '
          'centroid = Jacobian row-sum | pred_out = predictor output')


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description='Evaluate predictor MSE-to-goal for three training variants.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        '--checkpoints', nargs='+', required=True,
        help='Run directories (each must contain checkpoints/model_latest.pth '
             'and .hydra/config.yaml).',
    )
    p.add_argument(
        '--dataset-path', required=True,
        help='Path to the point_maze dataset directory.',
    )
    p.add_argument('--n-episodes', type=int, default=5,
                   help='Number of expert episodes to evaluate on.')
    p.add_argument('--epoch', type=int, default=None,
                   help='Checkpoint epoch to load (default: model_latest.pth).')
    p.add_argument('--img-size', type=int, default=224,
                   help='Image size passed to build_transform (must match training).')
    p.add_argument(
        '--frameskip', type=int, default=None,
        help='Frame subsampling interval (default: read from each run config, '
             'fallback 5).',
    )
    p.add_argument(
        '--device', default='cuda' if torch.cuda.is_available() else 'cpu',
    )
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

    # Frameskip: CLI override takes priority; otherwise read from first checkpoint.
    frameskip = args.frameskip
    if frameskip is None:
        frameskip = load_run_cfg(args.checkpoints[0])['frameskip']
    print(f'Loading episodes (frameskip={frameskip}) ...')
    episodes = load_episodes(args.dataset_path, args.n_episodes,
                             args.img_size, frameskip, args.device)
    print(f'Loaded {len(episodes)} episodes.\n')

    all_results: dict = {}

    for ckpt_dir in args.checkpoints:
        label = Path(ckpt_dir).name
        print(f'━━━  {label}')
        print(f'     {ckpt_dir}')
        try:
            result = evaluate_checkpoint(ckpt_dir, episodes, args.epoch, args.device)
        except (FileNotFoundError, KeyError) as e:
            print(f'     ERROR: {e}\n')
            continue
        s = result['straighten']
        print(
            f'     [{s}]  mean_final →'
            f'  inp={result["mean_final_mse"].get("inp", float("nan")):.4f}'
            f'  centroid={result["mean_final_mse"].get("centroid", float("nan")):.4f}'
            f'  pred_out={result["mean_final_mse"].get("pred_out", float("nan")):.4f}'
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
                'mean_auc_mse':   res['mean_auc_mse'],
                'episodes': [
                    {
                        'n_windows': ep['n_windows'],
                        'mse_traj':  ep['mse_traj'],
                    }
                    for ep in res['episodes']
                ],
            }
        with open(out_path, 'w') as f:
            json.dump(serialisable, f, indent=2)
        print(f'Results saved → {out_path}')


if __name__ == '__main__':
    main()
