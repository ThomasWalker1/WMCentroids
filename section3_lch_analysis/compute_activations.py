"""
Compute intermediate MLP-block input activations along a trajectory of frames.

For each MLP block l the activation at frame t is the hidden state entering the
block: the post-attention residual before layernorm_after (encoder) / norm2
(predictor).  This is the activation-based analogue of the LCH centroid; it
serves as a baseline in experiments where we compare LCH centroids against raw
intermediate representations.

Output .pt file:
    {
        "activations":           Tensor (T, L,      S, D),  # enc layers, S tokens, D dim
        "predictor_activations": Tensor (T, L_pred, D),     # last token only; optional
        "pixels":                Tensor (T, C, H, W),       # optional
    }

Usage:
    python compute_activations.py \
        --checkpoint $STABLEWM_HOME/pusht/lewm_object.ckpt \
        --source pusht_expert_train \
        --episode 0 \
        --output activations_pusht_ep0.pt
"""

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from compute_centroids import load_model, load_trajectory, compute_encoder_embeddings


# ---------------------------------------------------------------------------
# Hooks
# ---------------------------------------------------------------------------

class ViTMLPActivationHook:
    """
    Captures the hidden state entering each MLP block of a HuggingFace ViTEncoder
    (the input to layernorm_after, i.e. the post-attention residual).
    """

    def __init__(self, vit_encoder):
        self.layers = vit_encoder.layer
        self._inputs: dict[int, torch.Tensor] = {}
        self._hooks = []
        self._register()

    def _register(self):
        for i, vit_layer in enumerate(self.layers):
            self._hooks.append(
                vit_layer.layernorm_after.register_forward_pre_hook(
                    self._make_hook(i)
                )
            )

    def _make_hook(self, idx: int):
        def hook(module, args):
            self._inputs[idx] = args[0].detach().cpu()
        return hook

    def get_activations(self) -> torch.Tensor:
        """Return (B, L, S, D) and clear buffers."""
        L = len(self._inputs)
        acts = torch.stack([self._inputs[i] for i in range(L)], dim=1)
        self._inputs.clear()
        return acts

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


class PredictorMLPActivationHook:
    """
    Captures the hidden state entering each MLP block of the AR predictor
    (the input to norm2, i.e. the post-attention residual).
    """

    def __init__(self, transformer):
        self.layers = transformer.layers
        self._inputs: dict[int, torch.Tensor] = {}
        self._hooks = []
        self._register()

    def _register(self):
        for i, block in enumerate(self.layers):
            self._hooks.append(
                block.norm2.register_forward_pre_hook(self._make_hook(i))
            )

    def _make_hook(self, idx: int):
        def hook(module, args):
            self._inputs[idx] = args[0].detach().cpu()
        return hook

    def get_activations(self) -> torch.Tensor:
        """Return (B, L, T_seq, D) and clear buffers."""
        L = len(self._inputs)
        acts = torch.stack([self._inputs[i] for i in range(L)], dim=1)
        self._inputs.clear()
        return acts

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def compute_trajectory_activations(
    model,
    pixels: torch.Tensor,
    batch_size: int = 8,
) -> torch.Tensor:
    """
    Extract MLP-block input activations for every frame.

    Returns:
        Tensor (T, L, S, D) on CPU — all tokens, all layers.
    """
    vit_model = model.encoder
    vit_encoder = vit_model.encoder

    hook = ViTMLPActivationHook(vit_encoder)
    model.eval()
    T = pixels.shape[0]
    all_acts = []

    with torch.no_grad():
        for start in tqdm(range(0, T, batch_size), desc='computing encoder activations'):
            batch = pixels[start : start + batch_size]
            vit_model(batch, interpolate_pos_encoding=True)
            all_acts.append(hook.get_activations())  # (B, L, S, D)

    hook.remove()
    return torch.cat(all_acts, dim=0)  # (T, L, S, D)


def compute_predictor_activations(
    model,
    encoder_embs: torch.Tensor,
    actions: torch.Tensor,
    history_size: int = 3,
) -> torch.Tensor:
    """
    Extract MLP-block input activations at the last token for each prediction step.

    Returns:
        Tensor (T, L_pred, D) on CPU — last-token activation per layer per step.
    """
    transformer = model.predictor.transformer
    action_encoder = model.action_encoder

    expected_dim = action_encoder.patch_embed.in_channels
    raw_dim = actions.shape[-1]
    if raw_dim != expected_dim:
        if expected_dim % raw_dim != 0:
            raise ValueError(
                f'action_encoder expects {expected_dim}D input but actions are {raw_dim}D '
                f'and {expected_dim} is not divisible by {raw_dim}'
            )
        frameskip = expected_dim // raw_dim
        print(f'  stacking actions over frameskip={frameskip} ({raw_dim}D → {expected_dim}D)')
        T_act = actions.shape[0]
        pad = actions[:1].expand(frameskip - 1, -1)
        padded = torch.cat([pad, actions], dim=0)
        actions = torch.stack(
            [padded[t : t + frameskip].reshape(-1) for t in range(T_act)]
        )

    hook = PredictorMLPActivationHook(transformer)
    model.eval()

    T = encoder_embs.shape[0]
    H = history_size
    L = len(transformer.layers)
    D = encoder_embs.shape[-1]
    nan_row = torch.full((1, L, D), float('nan'))
    all_acts = []

    with torch.no_grad():
        for t in tqdm(range(T), desc='computing predictor activations'):
            start_t = max(0, t - H + 1)
            emb_win = encoder_embs[start_t : t + 1]
            act_win = actions[start_t : t + 1]

            if torch.isnan(act_win).any():
                all_acts.append(nan_row)
                hook._inputs.clear()
                continue

            if emb_win.shape[0] < H:
                pad_n = H - emb_win.shape[0]
                emb_win = torch.cat([emb_win[:1].expand(pad_n, -1), emb_win], dim=0)
                act_win = torch.cat([act_win[:1].expand(pad_n, -1), act_win], dim=0)

            emb_win = emb_win.unsqueeze(0)  # (1, H, D)
            act_win = act_win.unsqueeze(0)  # (1, H, A)

            act_emb = action_encoder(act_win)
            model.predictor(emb_win, act_emb)

            raw = hook.get_activations()       # (1, L, H, D)
            all_acts.append(raw[:, :, -1, :])  # (1, L, D) — last token

    hook.remove()
    return torch.cat(all_acts, dim=0)  # (T, L, D)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description='Compute intermediate MLP-block activations along a trajectory.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--checkpoint', required=True,
                   help='Path to _object.ckpt (JEPA model pickle)')
    p.add_argument('--source', required=True,
                   help='HDF5 dataset name or path to .pt/.npy pixel file')
    p.add_argument('--episode', type=int, default=0)
    p.add_argument('--img-size', type=int, default=224)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--output', default='activations.pt')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--save-pixels', action='store_true')
    p.add_argument('--history-size', type=int, default=3)
    p.add_argument('--no-predictor', action='store_true',
                   help='Skip predictor activation extraction')
    return p.parse_args()


def main():
    args = parse_args()
    print(f'device: {args.device}')
    print(f'loading model from {args.checkpoint}')
    model = load_model(args.checkpoint, args.device)

    print(f'loading trajectory: source={args.source!r}, episode={args.episode}')
    traj = load_trajectory(args.source, args.episode, args.img_size, args.device)
    pixels = traj['pixels']
    actions = traj.get('actions')
    T, C, H, W = pixels.shape
    print(f'  {T} frames, shape ({C}, {H}, {W})')

    enc_acts = compute_trajectory_activations(model, pixels, batch_size=args.batch_size)
    print(f'encoder activations: {tuple(enc_acts.shape)}  [T × L × S × D]')

    payload: dict = {'activations': enc_acts}

    if actions is not None and not args.no_predictor:
        print('extracting projected encoder embeddings for predictor ...')
        enc_embs = compute_encoder_embeddings(model, pixels, batch_size=args.batch_size)
        pred_acts = compute_predictor_activations(
            model, enc_embs.to(args.device), actions,
            history_size=args.history_size,
        )
        print(f'predictor activations: {tuple(pred_acts.shape)}  [T × L × D]')
        payload['predictor_activations'] = pred_acts
    elif actions is None:
        print('no actions found — skipping predictor activations')

    if args.save_pixels:
        payload['pixels'] = pixels.cpu()

    out_path = Path(args.output)
    torch.save(payload, out_path)
    print(f'saved → {out_path}')


if __name__ == '__main__':
    main()
