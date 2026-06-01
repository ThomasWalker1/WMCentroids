import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Random projection utilities (W2 ablation)
# ---------------------------------------------------------------------------

def make_random_projections(
    D: int, n_layers: int, seed: int = 42
) -> list[torch.Tensor]:
    """
    Return n_layers fixed (D, D) row-normalised Gaussian matrices.
    Layer l uses seed+l, so each layer gets a distinct projection.
    These replace Jacobian row-sums in the W2 ablation.
    """
    matrices = []
    for l in range(n_layers):
        rng = np.random.RandomState(seed + l)
        W = rng.randn(D, D).astype(np.float32)
        norms = np.linalg.norm(W, axis=1, keepdims=True) + 1e-8
        matrices.append(torch.from_numpy(W / norms))
    return matrices


# ---------------------------------------------------------------------------
# Hook: captures MLP-block inputs/outputs for all ViT layers in one pass
# ---------------------------------------------------------------------------

class ViTMLPCentroidHook:
    """
    Attaches forward hooks to every MLP block of a HuggingFace ViTEncoder.

    Sub-component boundaries:
        input  -- hidden state after the attention residual (before layernorm_after)
        output -- hidden state after the MLP residual      (ViTOutput return value)

    The centroid at the CLS token is the sum over the output rows of the
    input-output Jacobian, computed efficiently as ∇_{inp} sum(out[:, 0, :]).
    This covers both the residual path (identity Jacobian) and the MLP path.

    Args:
        vit_encoder: the ViTEncoder sub-module of a HuggingFace ViTModel
                     (i.e. jepa_model.encoder.encoder, which has .layer)
    """

    def __init__(self, vit_encoder):
        self.layers = vit_encoder.layer
        self._mlp_inputs: dict[int, torch.Tensor] = {}
        self._mlp_outputs: dict[int, torch.Tensor] = {}
        self._hooks = []
        self._register()

    def _register(self):
        for i, vit_layer in enumerate(self.layers):
            # hidden_states going into layernorm_after = MLP block input
            self._hooks.append(
                vit_layer.layernorm_after.register_forward_pre_hook(
                    self._make_input_hook(i)
                )
            )
            # ViTOutput return value (incl. residual) = MLP block output
            self._hooks.append(
                vit_layer.output.register_forward_hook(
                    self._make_output_hook(i)
                )
            )

    def _make_input_hook(self, idx: int):
        def hook(module, args):
            self._mlp_inputs[idx] = args[0]  # hidden_states before layernorm_after
        return hook

    def _make_output_hook(self, idx: int):
        def hook(module, args, output):
            self._mlp_outputs[idx] = output
        return hook

    def cls_centroids(
        self, rand_proj: "list[torch.Tensor] | None" = None
    ) -> torch.Tensor:
        """
        Compute CLS-token centroids for all hooked MLP blocks and clear buffers.

        Args:
            rand_proj: if None (default), compute Jacobian row-sums (true LCH
                       centroids).  If a list of (D, D) tensors (one per layer),
                       apply W_l @ inp_cls instead — used for the W2 ablation.

        Returns:
            Tensor (B, L, D) where B=batch, L=num_layers, D=hidden_dim.
        """
        L = len(self._mlp_inputs)
        centroids = []
        for i in range(L):
            inp = self._mlp_inputs[i]   # (B, S, D) — in the computation graph
            if rand_proj is None:
                out = self._mlp_outputs[i]  # (B, S, D)
                grad = torch.autograd.grad(
                    outputs=out[:, 0, :].sum(),
                    inputs=inp,
                    retain_graph=True,
                    create_graph=False,
                )[0]                             # (B, S, D)
                c = grad[:, 0, :].detach()       # (B, D)
            else:
                W = rand_proj[i].to(inp.device)  # (D, D)
                c = F.normalize(inp[:, 0, :].detach() @ W.T, dim=-1)  # (B, D)
            centroids.append(c)

        self._mlp_inputs.clear()
        self._mlp_outputs.clear()
        return torch.stack(centroids, dim=1)  # (B, L, D)

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


class PredictorMLPCentroidHook:
    """
    Hooks the MLP sub-component of every ConditionalBlock in the predictor.

    Sub-component boundaries:
        input  -- hidden state after the attention residual (entering norm2)
        output -- hidden state after the MLP residual (ConditionalBlock return value)

    The sub-component is: f(x) = x + gate_mlp * FeedForward(modulate(norm2(x), ...))

    Args:
        transformer: the Transformer sub-module of ARPredictor (has .layers)
    """

    def __init__(self, transformer):
        self.layers = transformer.layers
        self._mlp_inputs: dict[int, torch.Tensor] = {}
        self._mlp_outputs: dict[int, torch.Tensor] = {}
        self._hooks = []
        self._register()

    def _register(self):
        for i, block in enumerate(self.layers):
            self._hooks.append(
                block.norm2.register_forward_pre_hook(self._make_input_hook(i))
            )
            self._hooks.append(
                block.register_forward_hook(self._make_output_hook(i))
            )

    def _make_input_hook(self, idx: int):
        def hook(module, args):
            self._mlp_inputs[idx] = args[0]
        return hook

    def _make_output_hook(self, idx: int):
        def hook(module, args, output):
            self._mlp_outputs[idx] = output
        return hook

    def token_centroids(
        self, token_idx: int = -1,
        rand_proj: "list[torch.Tensor] | None" = None,
    ) -> torch.Tensor:
        """
        Compute the Jacobian row-sum centroid at the given token for all layers.

        Args:
            token_idx:  which token position to use (default: -1, last token).
            rand_proj:  if None, compute Jacobian row-sums; if a list of (D, D)
                        tensors, apply W_l @ inp_token instead (W2 ablation).

        Returns:
            Tensor (B, L, D).
        """
        L = len(self._mlp_inputs)
        centroids = []
        for i in range(L):
            inp = self._mlp_inputs[i]   # (B, T, D)
            if rand_proj is None:
                out = self._mlp_outputs[i]  # (B, T, D)
                grad = torch.autograd.grad(
                    outputs=out[:, token_idx, :].sum(),
                    inputs=inp,
                    retain_graph=True,
                    create_graph=False,
                )[0]                                            # (B, T, D)
                c = grad[:, token_idx, :].detach()              # (B, D)
            else:
                W = rand_proj[i].to(inp.device)
                c = F.normalize(inp[:, token_idx, :].detach() @ W.T, dim=-1)
            centroids.append(c)
        self._mlp_inputs.clear()
        self._mlp_outputs.clear()
        return torch.stack(centroids, dim=1)  # (B, L, D)

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])
_IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225])


def build_preprocessor(img_size: int = 224):
    """Return a callable that maps (C, H, W) uint8 or [0,1] float → normalised float."""
    import torchvision.transforms.functional as TF

    def preprocess(frame: torch.Tensor) -> torch.Tensor:
        if frame.dtype == torch.uint8:
            frame = frame.float() / 255.0
        elif frame.max() > 1.0:
            frame = frame.float() / 255.0
        frame = TF.resize(frame, [img_size, img_size], antialias=True)
        mean = _IMAGENET_MEAN.to(frame.device)
        std  = _IMAGENET_STD.to(frame.device)
        return (frame - mean[:, None, None]) / std[:, None, None]

    return preprocess


# ---------------------------------------------------------------------------
# Trajectory loading
# ---------------------------------------------------------------------------

def load_trajectory(
    source: str,
    episode: int,
    img_size: int,
    device: str,
) -> dict:
    """
    Load and preprocess a trajectory.

    source can be:
      - A HDF5 dataset name (resolved via $STABLEWM_HOME): loads the given episode.
      - A path ending in .pt / .pth / .npy: expected shape (T, C, H, W) or (T, H, W, C).

    Returns a dict with:
        'pixels':  Tensor (T, C, H, W) preprocessed frames on device
        'actions': Tensor (T, A) float actions on device, or absent if unavailable
    """
    path = Path(source)
    actions = None

    if path.suffix in ('.pt', '.pth'):
        data = torch.load(path, map_location='cpu', weights_only=False)
        if isinstance(data, dict):
            pixels = data.get('pixels', next(iter(data.values())))
            raw_act = data.get('actions')
            if raw_act is None:
                raw_act = data.get('action')
            if raw_act is not None:
                actions = torch.as_tensor(raw_act, dtype=torch.float32)
        else:
            pixels = data
    elif path.suffix == '.npy':
        pixels = torch.from_numpy(np.load(path))
    else:
        import stable_worldmodel as swm
        cache_dir = os.environ.get('STABLEWM_HOME')
        dataset = swm.data.HDF5Dataset(source, num_steps=1, cache_dir=cache_dir)
        ep_data = dataset.load_episode(episode)
        pixels = ep_data['pixels']          # (T, C, H, W) or (T, H, W, C)
        raw_act = ep_data.get('action')
        if raw_act is None:
            raw_act = ep_data.get('actions')
        if raw_act is not None:
            actions = torch.as_tensor(np.array(raw_act), dtype=torch.float32)

    # Ensure channel-first
    if pixels.ndim == 4 and pixels.shape[-1] in (1, 3):
        pixels = pixels.permute(0, 3, 1, 2).contiguous()

    preprocess = build_preprocessor(img_size)
    pixels = torch.stack([preprocess(f) for f in pixels])  # (T, C, H, W)

    result: dict = {'pixels': pixels.to(device)}
    if actions is not None:
        result['actions'] = actions.to(device)
    return result


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def compute_trajectory_centroids(
    model,
    pixels: torch.Tensor,
    batch_size: int = 1,
) -> torch.Tensor:
    """
    Compute MLP-block CLS centroids for every frame in a trajectory.

    Args:
        model:      JEPA model loaded from checkpoint (needs .encoder pointing
                    to a HuggingFace ViTModel).
        pixels:     (T, C, H, W) preprocessed frames on the target device.
        batch_size: Frames processed simultaneously. 1 is safest for memory.

    Returns:
        Tensor (T, L, D) — centroid per frame per MLP block, on CPU.
    """
    # Navigate to the HF ViTModel and its ViTEncoder
    if hasattr(model, 'encoder'):
        vit_model = model.encoder          # JEPA.encoder is the HF ViTModel
    else:
        vit_model = model
    vit_encoder = vit_model.encoder        # ViTModel.encoder has .layer

    hook = ViTMLPCentroidHook(vit_encoder)
    model.eval()

    T = pixels.shape[0]
    all_centroids = []

    for start in range(0, T, batch_size):
        batch = pixels[start : start + batch_size]   # (B, C, H, W)

        # torch.inference_mode(False) + enable_grad() are both required:
        # callers like the CEM solver use @torch.inference_mode(), which
        # torch.enable_grad() alone cannot override. Cloning batch ensures
        # we get a fresh non-inference tensor capable of joining the graph.
        with torch.inference_mode(False), torch.enable_grad():
            batch = batch.detach().clone().requires_grad_(True)  # leaf node for grad

            # Forward through the HF ViTModel (hooks fire, buffers are filled)
            out = vit_model(batch, interpolate_pos_encoding=True)
            # Touch the output so the graph is not immediately freed
            _ = out.last_hidden_state[:, 0].sum()

            centroids = hook.cls_centroids()  # (B, L, D) — clears buffers
        all_centroids.append(centroids.cpu())

    hook.remove()
    return torch.cat(all_centroids, dim=0)  # (T, L, D)


def compute_encoder_embeddings(
    model,
    pixels: torch.Tensor,
    batch_size: int = 32,
) -> torch.Tensor:
    """
    Extract projected CLS-token embeddings for every frame — the representation
    that is actually fed to the predictor.

    Returns Tensor (T, D_proj) on CPU.
    """
    vit_model = model.encoder
    projector = model.projector
    T = pixels.shape[0]
    embs = []
    with torch.no_grad():
        for start in range(0, T, batch_size):
            batch = pixels[start : start + batch_size]
            out = vit_model(batch, interpolate_pos_encoding=True)
            cls = out.last_hidden_state[:, 0]          # (B, D_enc)
            embs.append(projector(cls).cpu())           # (B, D_proj)
    return torch.cat(embs, dim=0)                       # (T, D_proj)


def compute_predictor_centroids(
    model,
    encoder_embs: torch.Tensor,
    actions: torch.Tensor,
    history_size: int = 3,
) -> torch.Tensor:
    """
    Compute MLP-block centroids at the last token for each prediction step t.

    For each t, the context window [t-H+1 .. t] is passed through the predictor
    and the LCH centroid is computed at the last (most recent) token position.
    This captures what each MLP block extracts from the latest frame embedding
    when predicting the next state.

    Args:
        model:         JEPA model.
        encoder_embs:  (T, D) projected encoder embeddings on device.
        actions:       (T, A) action vectors on device.
        history_size:  context window length (default 3, matching rollout).

    Returns:
        Tensor (T, L, D) on CPU.
    """
    transformer = model.predictor.transformer
    action_encoder = model.action_encoder

    # The action encoder was trained with frameskip-stacked actions.
    # Infer the frameskip from the mismatch between the model's expected
    # input dim and the raw action dim, then stack accordingly.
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
        # pad the start with the first action so every step has a full window
        pad = actions[:1].expand(frameskip - 1, -1)
        padded = torch.cat([pad, actions], dim=0)           # (T+fs-1, raw_dim)
        actions = torch.stack(
            [padded[t : t + frameskip].reshape(-1) for t in range(T_act)]
        )                                                    # (T, expected_dim)

    hook = PredictorMLPCentroidHook(transformer)
    model.eval()

    T = encoder_embs.shape[0]
    H = history_size
    L = len(model.predictor.transformer.layers)
    D = encoder_embs.shape[-1]
    nan_row = torch.full((1, L, D), float('nan'))
    all_centroids = []

    for t in range(T):
        start = max(0, t - H + 1)
        emb_win = encoder_embs[start : t + 1]   # (<=H, D)
        act_win = actions[start : t + 1]          # (<=H, A_eff)

        # Terminal frames have NaN actions — emit NaN centroid and skip.
        if torch.isnan(act_win).any():
            all_centroids.append(nan_row)
            hook._mlp_inputs.clear()
            hook._mlp_outputs.clear()
            continue

        # left-pad with the first frame if near the trajectory start
        if emb_win.shape[0] < H:
            pad = H - emb_win.shape[0]
            emb_win = torch.cat([emb_win[:1].expand(pad, -1), emb_win], dim=0)
            act_win = torch.cat([act_win[:1].expand(pad, -1), act_win], dim=0)

        # emb_win must be a leaf tensor for gradient computation
        emb_win = emb_win.detach().unsqueeze(0).requires_grad_(True)   # (1, H, D)
        act_win = act_win.unsqueeze(0)                                   # (1, H, A)

        act_emb = action_encoder(act_win)              # (1, H, A_emb)
        out = model.predictor(emb_win, act_emb)        # (1, H, D_out)
        _ = out[:, -1].sum()

        centroids = hook.token_centroids(token_idx=-1)  # (1, L, D)
        all_centroids.append(centroids.cpu())

    hook.remove()
    return torch.cat(all_centroids, dim=0)   # (T, L, D)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(checkpoint: str, device: str):
    """Load a JEPA model from an _object.ckpt or a Lightning checkpoint."""
    ckpt = Path(checkpoint)
    if not ckpt.exists():
        raise FileNotFoundError(f'Checkpoint not found: {ckpt}')

    obj = torch.load(ckpt, map_location=device, weights_only=False)

    # Unwrap Lightning module if needed
    if hasattr(obj, 'model'):
        obj = obj.model

    obj.eval()
    return obj


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description='Compute LCH centroids at the CLS token of the ViT encoder MLP blocks along a trajectory.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--checkpoint', required=True,
                   help='Path to _object.ckpt (JEPA model pickle)')
    p.add_argument('--source', required=True,
                   help='HDF5 dataset name or path to .pt/.npy pixel file')
    p.add_argument('--episode', type=int, default=0,
                   help='Episode index (HDF5 sources only)')
    p.add_argument('--img-size', type=int, default=224,
                   help='Image size fed to the encoder')
    p.add_argument('--batch-size', type=int, default=1,
                   help='Frames per forward pass (increase for speed, decrease for memory)')
    p.add_argument('--output', default='centroids.pt',
                   help='Output .pt file')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--save-pixels', action='store_true',
                   help='Include preprocessed pixel frames in the output file')
    p.add_argument('--history-size', type=int, default=3,
                   help='Predictor context window length (default matches rollout)')
    p.add_argument('--no-predictor', action='store_true',
                   help='Skip predictor centroid computation even if actions are available')
    return p.parse_args()


def main():
    args = parse_args()

    print(f'device: {args.device}')
    print(f'loading model from {args.checkpoint}')
    model = load_model(args.checkpoint, args.device)

    print(f'loading trajectory: source={args.source!r}, episode={args.episode}')
    traj = load_trajectory(args.source, args.episode, args.img_size, args.device)
    pixels  = traj['pixels']
    actions = traj.get('actions')
    T, C, H, W = pixels.shape
    print(f'  {T} frames, shape ({C}, {H}, {W})')
    if actions is not None:
        print(f'  actions shape: {tuple(actions.shape)}')

    enc_centroids = compute_trajectory_centroids(model, pixels, batch_size=args.batch_size)
    print(f'encoder centroids: {tuple(enc_centroids.shape)}  [T × L × D]')

    payload: dict = {'centroids': enc_centroids}

    if actions is not None and not args.no_predictor:
        print('extracting projected encoder embeddings for predictor ...')
        enc_embs = compute_encoder_embeddings(model, pixels, batch_size=args.batch_size)
        pred_centroids = compute_predictor_centroids(
            model, enc_embs.to(args.device), actions,
            history_size=args.history_size,
        )
        print(f'predictor centroids: {tuple(pred_centroids.shape)}  [T × L × D]')
        payload['predictor_centroids'] = pred_centroids
    elif actions is None:
        print('no actions found in trajectory — skipping predictor centroids')

    if args.save_pixels:
        payload['pixels'] = pixels.cpu()

    out_path = Path(args.output)
    torch.save(payload, out_path)
    print(f'saved → {out_path}')


if __name__ == '__main__':
    main()
