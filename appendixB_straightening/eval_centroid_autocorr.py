#!/usr/bin/env python
"""
eval_centroid_autocorr.py

Evaluate and compare centroid autocorrelation of pretrained VWorldModel encoders
on expert trajectories. Used to test whether straightening regularization during
training improves the directional consistency of encoder feature trajectories.

The 'centroid' at each DINOv2 block is the Jacobian row-sum of the FFN sub-component:
    centroid = ∇_{inp} sum(out[:, 0, :])
where inp is the hidden state entering norm2 (after attention residual) and out is
the block's return value (after FFN residual). This is the same definition used in
centroids_wm's ViTMLPCentroidHook, adapted for DINOv2 block structure.

Autocorrelation metric (lag-1):
    autocorr = Σ_t (Δz_t · Δz_{t+1}) / Σ_t ‖Δz_t‖²
where Δz_t = z_{t+1} - z_t. Higher = more consistent direction in latent space.

Usage
-----
    cd /path/to/centroids_straightening
    python eval_centroid_autocorr.py \\
        --checkpoints /path/to/run_no_straight /path/to/run_with_straight \\
        --dataset-path /path/to/data/point_maze \\
        --n-episodes 20 \\
        --device cuda

Each --checkpoints entry must be a run directory containing
    checkpoints/model_latest.pth   (or use --epoch N for model_N.pth)
and optionally
    hydra.yaml                      (parsed for run metadata / straighten flag)
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

# Add project root so checkpoint pickle loads can find model class definitions.
sys.path.insert(0, str(Path(__file__).parent))

# DINOv2 hub cache must be on sys.path so pickle can reconstruct encoder objects.
_hub_dinov2 = Path.home() / '.cache' / 'torch' / 'hub' / 'facebookresearch_dinov2_main'
if _hub_dinov2.exists():
    sys.path.insert(0, str(_hub_dinov2))


# ---------------------------------------------------------------------------
# DINOv2 FFN-block centroid hook (Jacobian row-sum)
# ---------------------------------------------------------------------------

class DinoV2MLPCentroidHook:
    """
    Hooks the FFN sub-component of every block in a DINOv2 ViT.

    Boundaries:
        input  -- hidden state after attention residual (entering norm2)
        output -- hidden state after FFN residual (block return value)

    CLS centroid = ∇_{inp} sum(out[:, 0, :])

    Covers both the residual identity path and the nonlinear FFN path,
    consistent with centroids_wm's ViTMLPCentroidHook definition.

    Args:
        blocks: iterable of DINOv2 Block modules (e.g. dino_vit.blocks)
    """

    def __init__(self, blocks):
        self.blocks = list(blocks)
        self._mlp_inputs: dict[int, torch.Tensor] = {}
        self._mlp_outputs: dict[int, torch.Tensor] = {}
        self._hooks: list = []
        self._register()

    def _register(self):
        for i, block in enumerate(self.blocks):
            # hidden state *before* norm2 = after attention residual
            self._hooks.append(
                block.norm2.register_forward_pre_hook(self._make_input_hook(i))
            )
            # block return value = after FFN residual
            self._hooks.append(
                block.register_forward_hook(self._make_output_hook(i))
            )

    def _make_input_hook(self, idx: int):
        def hook(module, args):
            self._mlp_inputs[idx] = args[0]
        return hook

    def _make_output_hook(self, idx: int):
        def hook(module, args, output):
            # DINOv2 blocks return a plain tensor; guard against tuple in case.
            self._mlp_outputs[idx] = output[0] if isinstance(output, tuple) else output
        return hook

    def cls_centroids(self) -> torch.Tensor:
        """
        Compute CLS-token Jacobian row-sum centroids for all hooked blocks.
        Clears internal buffers after use.

        Returns:
            Tensor (B, L, D) — batch × layers × hidden_dim, on the same device
            as the activations but detached from the graph.
        """
        L = len(self._mlp_inputs)
        centroids = []
        for i in range(L):
            inp = self._mlp_inputs[i]   # (B, S, D) — in computation graph
            out = self._mlp_outputs[i]  # (B, S, D)
            grad = torch.autograd.grad(
                outputs=out[:, 0, :].sum(),
                inputs=inp,
                retain_graph=True,       # other layers' graph paths still needed
                create_graph=False,
            )[0]                                        # (B, S, D)
            centroids.append(grad[:, 0, :].detach())   # (B, D) — CLS row only
        self._mlp_inputs.clear()
        self._mlp_outputs.clear()
        return torch.stack(centroids, dim=1)            # (B, L, D)

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


# ---------------------------------------------------------------------------
# Autocorrelation metric
# ---------------------------------------------------------------------------

def lag1_autocorr(traj: torch.Tensor) -> float:
    """
    Lag-1 vector autocorrelation of a trajectory.

    Args:
        traj: (T, D) or (T, L, D).
              For (T, L, D), computes per-layer and returns the mean.

    Returns:
        Scalar: Σ(Δz_t · Δz_{t+1}) / Σ‖Δz_t‖²
        Positive = consistently aligned consecutive steps (straighter path).
    """
    if traj.ndim == 3:
        T, L, D = traj.shape
        vals = [lag1_autocorr(traj[:, l, :]) for l in range(L)]
        valid = [v for v in vals if not np.isnan(v)]
        return float(np.mean(valid)) if valid else float('nan')

    T, D = traj.shape
    if T < 3:
        return float('nan')

    deltas = traj[1:] - traj[:-1]                        # (T-1, D)
    d0 = deltas[:-1]                                      # (T-2, D)
    d1 = deltas[1:]                                       # (T-2, D)
    numerator   = float((d0 * d1).sum())
    denominator = float((deltas * deltas).sum()) + 1e-12
    return numerator / denominator


def lag1_autocorr_per_layer(traj: torch.Tensor) -> list[float]:
    """Per-layer autocorrelation. traj: (T, L, D) → list of L floats."""
    T, L, D = traj.shape
    return [lag1_autocorr(traj[:, l, :]) for l in range(L)]


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------

def build_transform(img_size: int = 224) -> transforms.Compose:
    """Match the default_transform used during VWorldModel training."""
    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])


# ---------------------------------------------------------------------------
# Centroid and embedding computation
# ---------------------------------------------------------------------------

def compute_trajectory_centroids(
    encoder,
    frames: torch.Tensor,
    batch_size: int = 1,
) -> torch.Tensor:
    """
    Compute per-frame DINOv2 FFN-block CLS centroids (Jacobian row-sums).

    Args:
        encoder:    DinoV2Encoder loaded from checkpoint.
                    encoder.base_model must be a DINOv2 ViT with .blocks.
        frames:     (T, C, H, W) preprocessed frames, on device.
        batch_size: frames per forward pass; 1 is safest for memory.

    Returns:
        Tensor (T, L, D) on CPU — centroid per frame per FFN block.
    """
    dino = encoder.base_model
    blocks = dino.blocks
    hook = DinoV2MLPCentroidHook(blocks)
    encoder.eval()

    all_centroids = []
    T = frames.shape[0]

    for start in range(0, T, batch_size):
        batch = frames[start : start + batch_size]   # (B, C, H, W)

        # inference_mode(False) + enable_grad() are both required:
        # torch.enable_grad() alone cannot override @inference_mode contexts
        # from callers. clone().requires_grad_(True) makes batch a graph leaf.
        with torch.inference_mode(False), torch.enable_grad():
            batch = batch.detach().clone().requires_grad_(True)
            dino.forward_features(batch)             # hooks fire, buffers fill
            centroids = hook.cls_centroids()         # (B, L, D), clears buffers

        all_centroids.append(centroids.cpu())

    hook.remove()
    return torch.cat(all_centroids, dim=0)           # (T, L, D)


def compute_trajectory_cls_embs(
    encoder,
    frames: torch.Tensor,
    batch_size: int = 32,
) -> torch.Tensor:
    """
    Extract DINOv2 CLS token embeddings for every frame (no gradients).

    Returns Tensor (T, D) on CPU.
    """
    dino = encoder.base_model
    encoder.eval()
    T = frames.shape[0]
    all_embs = []
    with torch.no_grad():
        for start in range(0, T, batch_size):
            batch = frames[start : start + batch_size]
            feats = dino.forward_features(batch)
            all_embs.append(feats['x_norm_clstoken'].cpu())   # (B, D)
    return torch.cat(all_embs, dim=0)                         # (T, D)


def compute_trajectory_patch_embs(
    encoder,
    frames: torch.Tensor,
    batch_size: int = 32,
) -> torch.Tensor:
    """
    Extract mean patch-token embeddings for every frame (no gradients).
    The straightening loss operates on patch tokens, so this directly
    measures what straightening regularizes.

    Returns Tensor (T, D) on CPU.
    """
    dino = encoder.base_model
    encoder.eval()
    T = frames.shape[0]
    all_embs = []
    with torch.no_grad():
        for start in range(0, T, batch_size):
            batch = frames[start : start + batch_size]
            feats = dino.forward_features(batch)
            patch_mean = feats['x_norm_patchtokens'].mean(dim=1)  # (B, D)
            all_embs.append(patch_mean.cpu())
    return torch.cat(all_embs, dim=0)                             # (T, D)


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_episodes_point_maze(
    data_path: str,
    n_episodes: int,
    img_size: int,
    device: str,
) -> list[dict]:
    """
    Load PointMaze expert trajectories.

    Returns list of dicts:
        'frames':  (T, C, H, W) float tensor on device, normalised [0.5-mean]
        'actions': (T, A) float tensor on device
        'T':       trajectory length
    """
    from datasets.point_maze_dset import PointMazeDataset

    import os
    hdf5_path = os.path.join(data_path, "obses", "obses.h5")
    use_hdf5 = os.path.exists(hdf5_path)
    transform = build_transform(img_size)
    dset = PointMazeDataset(
        data_path=data_path,
        normalize_action=False,   # keep raw for reference; not needed for encoder eval
        use_preprocessed=False,
        use_frame_files=False,
        use_hdf5=use_hdf5,
        transform=transform,
    )

    n = min(n_episodes, len(dset))
    episodes = []
    for i in range(n):
        T = int(dset.get_seq_length(i))
        frames  = dset.load_visual_frames(i, list(range(T)))   # (T, C, H, W)
        actions = dset.actions[i, :T]                          # (T, A)
        episodes.append({
            'frames':  frames.to(device),
            'actions': actions.to(device),
            'T': T,
        })
        if (i + 1) % 10 == 0 or (i + 1) == n:
            print(f'  {i + 1}/{n} episodes loaded', flush=True)

    return episodes


def load_episodes_pusht(
    data_path: str,
    n_episodes: int,
    img_size: int,
    device: str,
) -> list[dict]:
    """Load PushT expert trajectories (reads from per-episode .mp4 video files)."""
    from datasets.pusht_dset import PushTDataset

    transform = build_transform(img_size)
    dset = PushTDataset(
        data_path=data_path,
        normalize_action=False,
        transform=transform,
    )

    n = min(n_episodes, len(dset))
    episodes = []
    for i in range(n):
        T = int(dset.get_seq_length(i))
        obs, act, _state, _info = dset.get_frames(i, list(range(T)))
        frames  = obs['visual']    # (T, C, H, W) already transformed
        actions = act              # (T, A)
        episodes.append({'frames': frames.to(device), 'actions': actions.to(device), 'T': T})
        if (i + 1) % 10 == 0 or (i + 1) == n:
            print(f'  {i + 1}/{n} episodes loaded', flush=True)

    return episodes


DATASET_LOADERS = {
    'point_maze': load_episodes_point_maze,
    'pusht':      load_episodes_pusht,
}


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_encoder_from_ckpt(ckpt_dir: str, epoch: Optional[int], device: str):
    """
    Load DinoV2Encoder from a VWorldModel run directory.

    The checkpoint stores the full encoder object (not a state_dict) under
    the key 'encoder', so the class definitions must be importable — hence the
    sys.path.insert at the top of this file.
    """
    ckpt_dir = Path(ckpt_dir)
    if epoch is not None:
        ckpt_file = ckpt_dir / 'checkpoints' / f'model_{epoch}.pth'
    else:
        ckpt_file = ckpt_dir / 'checkpoints' / 'model_latest.pth'

    if not ckpt_file.exists():
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_file}')

    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)

    if 'encoder' not in ckpt:
        raise KeyError(f"Key 'encoder' not in checkpoint. Available: {list(ckpt.keys())}")

    encoder = ckpt['encoder']
    # Unwrap DDP wrapper if present
    if hasattr(encoder, 'module'):
        encoder = encoder.module

    encoder.to(device)
    encoder.eval()
    return encoder


def get_run_metadata(ckpt_dir: str) -> dict:
    """
    Parse hydra.yaml in the run directory to extract training metadata.
    Returns a dict with 'straighten', 'encoder_lr', etc. (empty if unavailable).
    """
    hydra_yaml = Path(ckpt_dir) / 'hydra.yaml'
    if not hydra_yaml.exists():
        return {}
    try:
        from omegaconf import OmegaConf
        cfg = OmegaConf.load(hydra_yaml)
        training = cfg.get('training', {})
        return {
            'straighten':   str(training.get('straighten', 'False')),
            'encoder_lr':   str(training.get('encoder_lr', 'unknown')),
            'stop_grad':    str(training.get('stop_grad', 'True')),
            'vcreg':        str(training.get('vcreg', 'False')),
        }
    except Exception as e:
        print(f'  [warn] could not parse hydra.yaml: {e}')
        return {}


def make_label(ckpt_dir: str, meta: dict) -> str:
    """Build a short human-readable label for this run."""
    name = Path(ckpt_dir).name
    s = meta.get('straighten', 'False')
    if s and s.lower() not in ('false', 'none', '0'):
        return f'{name}  [straight={s}]'
    return f'{name}  [no-straight]'


# ---------------------------------------------------------------------------
# Per-model evaluation
# ---------------------------------------------------------------------------

def evaluate_encoder(
    encoder,
    episodes: list[dict],
    compute_centroids: bool = True,
    centroid_batch_size: int = 1,
    verbose: bool = True,
) -> dict:
    """
    Compute centroid and embedding autocorrelations on all episodes.

    Returns dict:
        cls_autocorr:          list[float]  — per-episode CLS-emb autocorrelation
        patch_autocorr:        list[float]  — per-episode patch-mean autocorrelation
        centroid_autocorr:     list[float]  — per-episode mean-across-layers centroid AC
        centroid_per_layer:    list[list]   — per-episode per-layer centroid AC  (L floats)
        n_layers:              int
    """
    results: dict = {
        'cls_autocorr':       [],
        'patch_autocorr':     [],
        'centroid_autocorr':  [],
        'centroid_per_layer': [],
        'n_layers':           0,
    }

    for ep_idx, ep in enumerate(episodes):
        frames = ep['frames']    # (T, C, H, W)

        # --- CLS embedding autocorrelation (fast, no Jacobians) ---
        cls_embs = compute_trajectory_cls_embs(encoder, frames)      # (T, D)
        results['cls_autocorr'].append(lag1_autocorr(cls_embs))

        # --- Patch-mean embedding autocorrelation ---
        # Directly measures what the straightening loss regularizes.
        patch_embs = compute_trajectory_patch_embs(encoder, frames)  # (T, D)
        results['patch_autocorr'].append(lag1_autocorr(patch_embs))

        # --- Centroid autocorrelation (Jacobian row-sums, per layer) ---
        if compute_centroids:
            centroids = compute_trajectory_centroids(               # (T, L, D)
                encoder, frames, batch_size=centroid_batch_size
            )
            results['n_layers'] = centroids.shape[1]
            results['centroid_autocorr'].append(lag1_autocorr(centroids))
            results['centroid_per_layer'].append(
                lag1_autocorr_per_layer(centroids)
            )

        if verbose and ((ep_idx + 1) % 5 == 0 or (ep_idx + 1) == len(episodes)):
            msg = (f'    ep {ep_idx + 1}/{len(episodes)}'
                   f'  cls_ac={results["cls_autocorr"][-1]:+.4f}'
                   f'  patch_ac={results["patch_autocorr"][-1]:+.4f}')
            if compute_centroids and results['centroid_autocorr']:
                msg += f'  centroid_ac={results["centroid_autocorr"][-1]:+.4f}'
            print(msg, flush=True)

    return results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def mean_std(vals: list[float]) -> tuple[float, float]:
    valid = [v for v in vals if not np.isnan(v)]
    if not valid:
        return float('nan'), float('nan')
    return float(np.mean(valid)), float(np.std(valid))


def print_summary_table(all_results: dict[str, dict]):
    w = 44
    print()
    print('=' * (w + 44))
    print('CENTROID AUTOCORRELATION EVALUATION SUMMARY')
    print('=' * (w + 44))
    hdr = f'{"Model":<{w}}  {"cls_ac":>12}  {"patch_ac":>12}  {"centroid_ac":>12}'
    print(hdr)
    print('-' * (w + 44))

    for label, res in all_results.items():
        cls_m, cls_s   = mean_std(res['cls_autocorr'])
        pat_m, pat_s   = mean_std(res['patch_autocorr'])
        c_str = '     n/a'
        if res['centroid_autocorr']:
            c_m, c_s = mean_std(res['centroid_autocorr'])
            c_str = f'{c_m:+.4f}±{c_s:.3f}'

        print(
            f'{label[:w]:<{w}}'
            f'  {cls_m:+.4f}±{cls_s:.3f}'
            f'  {pat_m:+.4f}±{pat_s:.3f}'
            f'  {c_str:>12}'
        )

    print('=' * (w + 44))
    print()
    print('  cls_ac     : lag-1 autocorr of DINOv2 CLS-token embeddings')
    print('  patch_ac   : lag-1 autocorr of mean patch-token embeddings')
    print('               (directly measures what the straightening loss regularizes)')
    print('  centroid_ac: lag-1 autocorr of Jacobian row-sum centroids (mean over layers)')
    print()
    print('  Higher values = more consistent (straighter) latent trajectory.')
    print()

    # Per-layer breakdown if centroids were computed
    any_centroids = any(r['centroid_per_layer'] for r in all_results.values())
    if any_centroids:
        n_layers = max(
            (r['n_layers'] for r in all_results.values() if r['n_layers'] > 0),
            default=0,
        )
        if n_layers > 0:
            print('Per-layer centroid autocorrelation (mean across episodes):')
            print(f'  {"Layer":<6}', end='')
            for label in all_results:
                short = label[:20]
                print(f'  {short:>20}', end='')
            print()
            print('  ' + '-' * (8 + 22 * len(all_results)))
            for l in range(n_layers):
                print(f'  {l:<6}', end='')
                for res in all_results.values():
                    if res['centroid_per_layer']:
                        layer_vals = [ep[l] for ep in res['centroid_per_layer']
                                      if l < len(ep)]
                        m, _ = mean_std(layer_vals)
                        print(f'  {m:>+20.4f}', end='')
                    else:
                        print(f'  {"n/a":>20}', end='')
                print()
            print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description='Evaluate centroid autocorrelation of pretrained VWorldModels.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        '--checkpoints', nargs='+', required=True,
        help='Run directories, each containing checkpoints/model_latest.pth'
             ' and optionally hydra.yaml.',
    )
    p.add_argument(
        '--dataset-path', required=True,
        help='Root path to the dataset (e.g. /data/point_maze).',
    )
    p.add_argument(
        '--dataset-type', default='point_maze',
        choices=list(DATASET_LOADERS.keys()),
    )
    p.add_argument(
        '--n-episodes', type=int, default=20,
        help='Number of expert episodes to evaluate on.',
    )
    p.add_argument('--epoch', type=int, default=None,
                   help='Checkpoint epoch to load (default: model_latest.pth).')
    p.add_argument('--img-size', type=int, default=224)
    p.add_argument(
        '--device', default='cuda' if torch.cuda.is_available() else 'cpu',
    )
    p.add_argument(
        '--no-centroids', action='store_true',
        help='Skip Jacobian centroid computation (slow); only report embedding autocorr.',
    )
    p.add_argument(
        '--centroid-batch-size', type=int, default=1,
        help='Frames per forward pass for centroid computation. 1 is safest for memory.',
    )
    p.add_argument(
        '--output', default=None,
        help='Save full results to this JSON file.',
    )
    return p.parse_args()


def main():
    args = parse_args()

    print(f'device      : {args.device}')
    print(f'dataset     : {args.dataset_path!r}  ({args.dataset_type})')
    print(f'n_episodes  : {args.n_episodes}')
    print(f'centroids   : {not args.no_centroids}')
    print()

    # Load episodes once — shared across all models.
    print('Loading expert episodes ...')
    loader = DATASET_LOADERS[args.dataset_type]
    episodes = loader(args.dataset_path, args.n_episodes, args.img_size, args.device)
    print(f'Loaded {len(episodes)} episodes.\n')

    all_results: dict[str, dict] = {}
    all_meta:    dict[str, dict] = {}

    for ckpt_dir in args.checkpoints:
        meta  = get_run_metadata(ckpt_dir)
        label = make_label(ckpt_dir, meta)
        print(f'─── {label}')
        print(f'    dir: {ckpt_dir}')
        if meta:
            print(f'    straighten={meta.get("straighten")}  '
                  f'encoder_lr={meta.get("encoder_lr")}  '
                  f'vcreg={meta.get("vcreg")}')

        try:
            encoder = load_encoder_from_ckpt(ckpt_dir, args.epoch, args.device)
        except (FileNotFoundError, KeyError) as e:
            print(f'    ERROR loading checkpoint: {e}\n')
            continue

        # Count DINOv2 blocks for informational output
        n_blocks = len(encoder.base_model.blocks)
        print(f'    encoder: {type(encoder).__name__}  '
              f'blocks={n_blocks}  '
              f'feature_key={encoder.feature_key}')
        print()

        results = evaluate_encoder(
            encoder, episodes,
            compute_centroids=not args.no_centroids,
            centroid_batch_size=args.centroid_batch_size,
            verbose=True,
        )

        cls_m, _ = mean_std(results['cls_autocorr'])
        pat_m, _ = mean_std(results['patch_autocorr'])
        summary  = f'  cls_ac={cls_m:+.4f}  patch_ac={pat_m:+.4f}'
        if results['centroid_autocorr']:
            c_m, _ = mean_std(results['centroid_autocorr'])
            summary += f'  centroid_ac={c_m:+.4f}'
        print(summary)
        print()

        all_results[label] = results
        all_meta[label]    = meta

    if not all_results:
        print('No models evaluated — check checkpoint paths.')
        return

    print_summary_table(all_results)

    if args.output:
        # Flatten for JSON serialisation
        serialisable = {}
        for label, res in all_results.items():
            serialisable[label] = {
                'meta': all_meta.get(label, {}),
                'cls_autocorr':       res['cls_autocorr'],
                'patch_autocorr':     res['patch_autocorr'],
                'centroid_autocorr':  res['centroid_autocorr'],
                'centroid_per_layer': res['centroid_per_layer'],
                'n_layers':           res['n_layers'],
                'cls_mean':     float(np.nanmean(res['cls_autocorr']))
                                if res['cls_autocorr'] else None,
                'patch_mean':   float(np.nanmean(res['patch_autocorr']))
                                if res['patch_autocorr'] else None,
                'centroid_mean': float(np.nanmean(res['centroid_autocorr']))
                                 if res['centroid_autocorr'] else None,
            }
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, 'w') as f:
            json.dump(serialisable, f, indent=2)
        print(f'Results saved → {out_path}')


if __name__ == '__main__':
    main()
