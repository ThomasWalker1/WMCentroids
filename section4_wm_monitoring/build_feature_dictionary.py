"""build_feature_dictionary.py

Offline script: samples N_train observations from the training dataset and
builds feature dictionaries for two representations, treated per-layer:

  centroid   — LCH centroid at each ViT MLP block; ViTMLPCentroidHook gives
               (B, L_enc, D_enc); one dictionary per layer.
               L2-normalised before fitting (all information is directional;
               within-layer norm variance is essentially zero ~14.0 ± 0.0001).

  activation — CLS-token hidden state at each ViT layer; same per-layer
               treatment and L2 normalisation (norms vary 3.6–15.9 across
               layers but are nearly constant within each layer).

  embedding  — projected encoder output (model.projector(cls)), a single
               dictionary (lower-dimensional; used for planning OOD proxy).

For each representation the pipeline per layer is:
    L2-normalise → StandardScaler → PCA (n_components) → MiniBatchDictionaryLearning (K atoms)

Frames are processed in batches (--batch-size) to amortise GPU overhead.
One frame is sampled per training episode.

Output: STABLEWM_HOME/pusht/feature_dicts.pt
    Keys:
        'centroid'   : list of L dicts (one per ViT layer)
        'activation' : list of L dicts (one per ViT layer)
        'embedding'  : dict (single pipeline)
        'meta'       : build metadata

Usage:
    python build_feature_dictionary.py \\
        --policy pusht/lewm \\
        --dataset pusht_expert_train \\
        --n-train 2000 --n-atoms 64 --n-components 64 \\
        --batch-size 8 --seed 42 --device cuda
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

os.environ["MUJOCO_GL"] = "osmesa"
os.environ.setdefault("STABLEWM_HOME", str(Path.home() / ".stable-wm"))

import stable_worldmodel as swm
from centroids import load_model, ViTMLPCentroidHook, load_trajectory, make_random_projections
from eval_planning_diagnostic import _resolve_ckpt


# ---------------------------------------------------------------------------
# Batch representation extractors (CLS token only, per ViT layer)
# ---------------------------------------------------------------------------

def compute_centroids_batch(
    vit_model, frames: torch.Tensor, normalize: bool = True,
    rand_proj: "list | None" = None,
) -> np.ndarray:
    """
    LCH CLS-token centroid at each ViT MLP block for a batch of frames.

    frames: (B, C, H, W) on device, pre-normalised.
    rand_proj: if not None, a list of (D, D) tensors replacing Jacobians (W2 ablation).
    Returns: (B, L, D) float32.  L2-normalised per-layer if normalize=True.
    """
    hook = ViTMLPCentroidHook(vit_model.encoder)
    if rand_proj is None:
        with torch.inference_mode(False), torch.enable_grad():
            f = frames.detach().clone().requires_grad_(True)
            vit_model(f, interpolate_pos_encoding=True)
            c = hook.cls_centroids()
    else:
        with torch.no_grad():
            vit_model(frames, interpolate_pos_encoding=True)
            c = hook.cls_centroids(rand_proj=rand_proj)
    hook.remove()
    c_np = c.detach().cpu().float().numpy()
    if normalize:
        norms = np.linalg.norm(c_np, axis=-1, keepdims=True) + 1e-8
        c_np = c_np / norms
    return c_np


@torch.no_grad()
def compute_activations_batch(
    vit_model, frames: torch.Tensor, normalize: bool = True
) -> np.ndarray:
    """
    CLS-token hidden state at each ViT layer for a batch of frames.

    frames: (B, C, H, W) on device.
    Returns: (B, L, D) float32.  L2-normalised per-layer if normalize=True.
    """
    L = len(vit_model.encoder.layer)
    layer_outputs: dict[int, torch.Tensor] = {}
    hooks = []
    for i, vit_layer in enumerate(vit_model.encoder.layer):
        def _make_hook(idx: int):
            def hook(module, args, output):
                hs = output[0] if isinstance(output, tuple) else output
                layer_outputs[idx] = hs[:, 0, :].detach()  # (B, D) CLS token
            return hook
        hooks.append(vit_layer.register_forward_hook(_make_hook(i)))

    vit_model(frames, interpolate_pos_encoding=True)
    for h in hooks:
        h.remove()

    stacked = torch.stack([layer_outputs[i] for i in range(L)], dim=1)  # (B, L, D)
    a_np = stacked.cpu().float().numpy()
    if normalize:
        norms = np.linalg.norm(a_np, axis=-1, keepdims=True) + 1e-8
        a_np = a_np / norms
    return a_np


@torch.no_grad()
def compute_embedding_batch(model, frames: torch.Tensor) -> np.ndarray:
    """
    Projected encoder output for a batch of frames.

    frames: (B, C, H, W) on device.
    Returns: (B, D_proj) float32.
    """
    out = model.encoder(frames, interpolate_pos_encoding=True)
    cls = out.last_hidden_state[:, 0]   # (B, D_enc)
    emb = model.projector(cls)          # (B, D_proj)
    return emb.detach().cpu().float().numpy()


# ---------------------------------------------------------------------------
# Single-frame wrappers (used by eval_feature_dict.py at inference time)
# ---------------------------------------------------------------------------

def compute_centroids_single(
    vit_model, frame: torch.Tensor, normalize: bool = True,
    rand_proj: "list | None" = None,
) -> np.ndarray:
    """frame: (1, C, H, W).  Returns (L, D)."""
    return compute_centroids_batch(vit_model, frame, normalize=normalize, rand_proj=rand_proj)[0]


def compute_activations_single(
    vit_model, frame: torch.Tensor, normalize: bool = True
) -> np.ndarray:
    """frame: (1, C, H, W).  Returns (L, D)."""
    return compute_activations_batch(vit_model, frame, normalize=normalize)[0]


def compute_projected_embedding(model, frame: torch.Tensor) -> np.ndarray:
    """frame: (1, C, H, W).  Returns (D_proj,)."""
    return compute_embedding_batch(model, frame)[0]


# ---------------------------------------------------------------------------
# Dictionary fitting
# ---------------------------------------------------------------------------

def fit_dictionary(matrix: np.ndarray, n_components: int, n_atoms: int, seed: int) -> dict:
    """
    Fit StandardScaler -> PCA -> MiniBatchDictionaryLearning on a data matrix.
    Input vectors should already be L2-normalised.

    n_components : upper bound on PCA components
    n_atoms      : number of dictionary atoms
    Returns dict with keys: scaler, pca, dict_learner, train_matrix,
                             n_95_components, explained_variance_ratio
    """
    from sklearn.decomposition import PCA, MiniBatchDictionaryLearning
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X = scaler.fit_transform(matrix)

    max_comp = min(n_components, X.shape[0] - 1, X.shape[1])
    pca = PCA(n_components=max_comp, random_state=seed, svd_solver='randomized')
    X_pca = pca.fit_transform(X)
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    n_95 = int(np.searchsorted(cumvar, 0.95)) + 1

    actual_atoms = min(n_atoms, X_pca.shape[0] - 1, X_pca.shape[1])
    n_nonzero = max(1, min(4, actual_atoms // 16))
    dict_learner = MiniBatchDictionaryLearning(
        n_components=actual_atoms,
        alpha=1.0,
        max_iter=300,
        random_state=seed,
        transform_algorithm='omp',
        transform_n_nonzero_coefs=n_nonzero,
        n_jobs=-1,
    )
    dict_learner.fit(X_pca)

    return {
        'scaler': scaler,
        'pca': pca,
        'dict_learner': dict_learner,
        'train_matrix': matrix,
        'n_95_components': n_95,
        'explained_variance_ratio': pca.explained_variance_ratio_,
    }


# ---------------------------------------------------------------------------
# Helpers for test-time inference (used by eval_feature_dict.py)
# ---------------------------------------------------------------------------

def sparse_code(pipeline: dict, vec: np.ndarray) -> np.ndarray:
    """
    Project a raw representation vector through scaler+PCA, then OMP sparse code.
    Returns (n_atoms,) float32.

    Uses sparse_encode directly with n_jobs=1 to avoid joblib worker forking
    overhead (and OOM) when called per-step at inference time.
    """
    from sklearn.decomposition import sparse_encode
    x = pipeline['scaler'].transform(vec.reshape(1, -1))
    x_pca = pipeline['pca'].transform(x)
    dl = pipeline['dict_learner']
    code = sparse_encode(
        x_pca, dl.components_,
        algorithm='omp',
        n_nonzero_coefs=dl.transform_n_nonzero_coefs,
        n_jobs=1,
    )
    return code[0].astype(np.float32)


def reconstruction_error(pipeline: dict, vec: np.ndarray) -> float:
    """
    L2 distance between PCA-projected vector and its dictionary reconstruction.
    High → observation is OOD relative to training distribution.
    """
    x = pipeline['scaler'].transform(vec.reshape(1, -1))
    x_pca = pipeline['pca'].transform(x)
    code = sparse_code(pipeline, vec)   # reuse fixed single-job path
    x_recon = code.reshape(1, -1) @ pipeline['dict_learner'].components_
    return float(np.linalg.norm(x_pca - x_recon, axis=1)[0])


def code_cosine(code_a: np.ndarray, code_b: np.ndarray) -> float:
    """Cosine similarity between two sparse code vectors."""
    na = np.linalg.norm(code_a) + 1e-8
    nb = np.linalg.norm(code_b) + 1e-8
    return float(np.dot(code_a / na, code_b / nb))


def stage_assign(pipeline: dict, vec: np.ndarray) -> int:
    """
    Assign a stage label to a single representation vector.
    Returns -1 if the pipeline has no k-means model.
    """
    if 'kmeans' not in pipeline:
        return -1
    code = sparse_code(pipeline, vec).astype(np.float64)
    return int(pipeline['kmeans'].predict(code.reshape(1, -1))[0])


def add_stages_to_dict(
    dict_path: str | Path,
    n_stages: int = 5,
    seed: int = 42,
    verbose: bool = True,
) -> None:
    """
    Post-processing pass: load feature_dicts.pt, fit k-means on training sparse
    codes per layer, and save the k-means models back into the file.

    Runs in seconds since the dictionary and training codes are already computed.
    Adds 'kmeans' key to each layer pipeline and 'n_stages' to meta.

    n_stages: number of trajectory stages / clusters.
    """
    from sklearn.cluster import KMeans

    dict_path = Path(dict_path)
    payload = torch.load(dict_path, map_location='cpu', weights_only=False)
    meta = payload.get('meta', {})
    n_layers = meta.get('n_enc_layers', 0)

    def _fit_kmeans(pipe: dict, tag: str) -> None:
        X = pipe['scaler'].transform(pipe['train_matrix'])
        X_pca = pipe['pca'].transform(X)
        codes = pipe['dict_learner'].transform(X_pca)   # (N, n_atoms)
        km = KMeans(n_clusters=n_stages, random_state=seed, n_init=10)
        km.fit(codes)
        pipe['kmeans'] = km
        if verbose:
            counts = np.bincount(km.labels_, minlength=n_stages)
            print(f"  {tag}: inertia={km.inertia_:.1f}  "
                  f"stage sizes={counts.tolist()}")

    for rep_name in ['centroid', 'activation']:
        pipes = payload[rep_name]
        if verbose:
            print(f"\nFitting k-means ({n_stages} stages) on {rep_name} codes:")
        for l, pipe in enumerate(pipes):
            _fit_kmeans(pipe, f"{rep_name} L{l:2d}")

    if verbose:
        print("\nFitting k-means on embedding codes:")
    _fit_kmeans(payload['embedding'], 'embedding')

    payload['meta']['n_stages'] = n_stages
    torch.save(payload, dict_path)
    if verbose:
        print(f"\nSaved {dict_path}  (added k-means with {n_stages} stages per layer)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--policy', default='pusht/lewm')
    parser.add_argument('--dataset', default='pusht_expert_train')
    parser.add_argument('--n-train', type=int, default=2000,
                        help='Number of training frames (one per episode)')
    parser.add_argument('--n-atoms', type=int, default=64)
    parser.add_argument('--n-components', type=int, default=64)
    parser.add_argument('--batch-size', type=int, default=8,
                        help='Frames per GPU batch')
    parser.add_argument('--no-normalize-centroids', action='store_true')
    parser.add_argument('--no-normalize-activations', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', default='pusht/feature_dicts.pt')
    parser.add_argument('--use-random-projection', action='store_true',
                        help='W2 ablation: replace LCH centroids with random projections')
    parser.add_argument('--rp-seed', type=int, default=42,
                        help='Seed for random projection matrices (W2 ablation)')
    # SAE strategy (fd6/fd7)
    parser.add_argument('--use-sae', action='store_true',
                        help='Also fit TopK SAE pipelines (fd6: SAE centroid, fd7: SAE activation)')
    parser.add_argument('--sae-n-features', type=int, default=256,
                        help='Number of SAE features (overcomplete atoms)')
    parser.add_argument('--sae-k', type=int, default=4,
                        help='TopK sparsity for SAE (nonzero activations per sample)')
    parser.add_argument('--sae-epochs', type=int, default=200,
                        help='Training epochs for SAE')
    args = parser.parse_args()

    norm_c = not args.no_normalize_centroids
    norm_a = not args.no_normalize_activations

    # Auto-suffix output filename for variant builds
    if args.use_random_projection and args.output.endswith('.pt') and 'rp' not in args.output:
        args.output = args.output[:-3] + '_rp.pt'
    if args.use_sae and args.output.endswith('.pt') and 'sae' not in args.output:
        args.output = args.output[:-3] + '_sae.pt'

    # ---- Load model -------------------------------------------------------
    ckpt_path = _resolve_ckpt(args.policy)
    print(f"Loading model from {ckpt_path}")
    model = load_model(str(ckpt_path), device=args.device)
    model.eval()
    vit_model = model.encoder

    L_enc = len(vit_model.encoder.layer)
    print(f"ViT encoder layers: {L_enc}  |  normalize centroids={norm_c}  activations={norm_a}")

    # Build random projection matrices once (None means use true LCH centroids)
    rp_matrices = None
    if args.use_random_projection:
        # Infer D from a dummy forward pass
        dummy = torch.zeros(1, 3, 224, 224, device=args.device)
        from centroids import ViTMLPCentroidHook as _VH
        _hook = _VH(vit_model.encoder)
        with torch.no_grad():
            vit_model(dummy, interpolate_pos_encoding=True)
        D_enc = _hook._mlp_inputs[0].shape[-1]
        _hook._mlp_inputs.clear(); _hook._mlp_outputs.clear(); _hook.remove()
        rp_matrices = make_random_projections(D_enc, L_enc, seed=args.rp_seed)
        rp_matrices = [m.to(args.device) for m in rp_matrices]
        print(f"Random projection mode: D={D_enc}, n_layers={L_enc}, rp_seed={args.rp_seed}")

    # ---- Load training dataset --------------------------------------------
    stablewm_home = os.environ.get("STABLEWM_HOME", "")
    cache_dir = (
        Path(stablewm_home) if stablewm_home else Path(swm.data.utils.get_cache_dir())
    )
    import h5py
    _h5_path = cache_dir / f"{args.dataset}.h5"
    with h5py.File(_h5_path, 'r') as _f:
        _all_keys = list(_f.keys())
    _cache_candidates = ['action', 'proprio', 'state']
    _keys_to_cache = [k for k in _cache_candidates if k in _all_keys]
    dataset = swm.data.HDF5Dataset(
        args.dataset,
        keys_to_cache=_keys_to_cache,
        cache_dir=cache_dir,
    )
    col_name = 'episode_idx' if 'episode_idx' in dataset.column_names else 'ep_idx'
    ep_indices = np.unique(dataset.get_col_data(col_name))

    rng = np.random.default_rng(args.seed)
    n = min(args.n_train, len(ep_indices))
    sampled_eps = rng.choice(ep_indices, size=n, replace=False)
    print(f"Sampling {n} frames from {len(ep_indices)} episodes (1 frame each).")

    # ---- Collect frames ---------------------------------------------------
    centroid_mats: list[list[np.ndarray]] = [[] for _ in range(L_enc)]
    activation_mats: list[list[np.ndarray]] = [[] for _ in range(L_enc)]
    embedding_list: list[np.ndarray] = []

    frame_buffer: list[torch.Tensor] = []
    n_collected = 0

    def _flush_buffer():
        nonlocal n_collected
        if not frame_buffer:
            return
        batch = torch.stack(frame_buffer).to(args.device)   # (B, C, H, W)
        c_batch = compute_centroids_batch(vit_model, batch, normalize=norm_c, rand_proj=rp_matrices)
        a_batch = compute_activations_batch(vit_model, batch, normalize=norm_a)
        e_batch = compute_embedding_batch(model, batch)
        for b in range(len(frame_buffer)):
            for l in range(L_enc):
                centroid_mats[l].append(c_batch[b, l])
                activation_mats[l].append(a_batch[b, l])
            embedding_list.append(e_batch[b])
            n_collected += 1
        frame_buffer.clear()

    for i, ep_idx in enumerate(sampled_eps):
        if i % 100 == 0:
            print(f"  [{i}/{n}] Collecting frames...")
        try:
            traj = load_trajectory(args.dataset, int(ep_idx), img_size=224, device='cpu')
        except Exception as e:
            print(f"  Skipping ep {ep_idx}: {e}")
            continue
        pixels = traj['pixels']
        if len(pixels) == 0:
            continue
        t = int(rng.integers(0, len(pixels)))
        frame_buffer.append(pixels[t])
        if len(frame_buffer) >= args.batch_size:
            _flush_buffer()

    _flush_buffer()
    print(f"Collected {n_collected} frames.")

    if n_collected < 10:
        raise RuntimeError("Too few frames collected; check dataset loading.")

    embedding_mat = np.stack(embedding_list)
    D = centroid_mats[0][0].shape[0]
    print(f"Per-layer matrices: {n_collected} × {D}  ({L_enc} layers each for centroid and activation)")
    print(f"Embedding matrix:   {embedding_mat.shape}")

    # ---- Fit per-layer dictionaries ----------------------------------------
    centroid_pipes: list[dict] = []
    for l in range(L_enc):
        mat = np.stack(centroid_mats[l])
        print(f"\nFitting centroid  L{l:2d}  {mat.shape}...")
        pipe = fit_dictionary(mat, args.n_components, args.n_atoms, args.seed)
        n95 = pipe['n_95_components']
        cumvar = float(np.cumsum(pipe['explained_variance_ratio'])[-1]) * 100
        print(f"  PCA {pipe['pca'].n_components_} components: {cumvar:.1f}% variance; {n95} for 95%")
        centroid_pipes.append(pipe)

    activation_pipes: list[dict] = []
    for l in range(L_enc):
        mat = np.stack(activation_mats[l])
        print(f"Fitting activation L{l:2d}  {mat.shape}...")
        pipe = fit_dictionary(mat, args.n_components, args.n_atoms, args.seed)
        n95 = pipe['n_95_components']
        cumvar = float(np.cumsum(pipe['explained_variance_ratio'])[-1]) * 100
        print(f"  PCA {pipe['pca'].n_components_} components: {cumvar:.1f}% variance; {n95} for 95%")
        activation_pipes.append(pipe)

    print("\nFitting embedding dictionary...")
    embedding_pipe = fit_dictionary(embedding_mat, args.n_components, args.n_atoms, args.seed)
    n95 = embedding_pipe['n_95_components']
    cumvar = float(np.cumsum(embedding_pipe['explained_variance_ratio'])[-1]) * 100
    print(f"  PCA {embedding_pipe['pca'].n_components_} components: {cumvar:.1f}% variance; {n95} for 95%")

    # ---- Optional SAE pipelines (fd6/fd7) ----------------------------------
    sae_centroid_pipes: list[dict] = []
    sae_activation_pipes: list[dict] = []
    if args.use_sae:
        from sae import fit_sae_pipeline
        sae_n_features = args.sae_n_features
        sae_k = args.sae_k
        print(f"\n{'='*60}")
        print(f"Fitting SAE pipelines (fd6/fd7): n_features={sae_n_features}  k={sae_k}")
        print(f"{'='*60}")
        for l in range(L_enc):
            mat = np.stack(centroid_mats[l])
            print(f"\nSAE centroid  L{l:2d}...")
            pipe = centroid_pipes[l]
            sae_pipe = fit_sae_pipeline(
                mat, pipe['scaler'], pipe['pca'],
                n_features=sae_n_features, k=sae_k,
                n_epochs=args.sae_epochs, seed=args.seed,
            )
            sae_centroid_pipes.append(sae_pipe)

        for l in range(L_enc):
            mat = np.stack(activation_mats[l])
            print(f"\nSAE activation L{l:2d}...")
            pipe = activation_pipes[l]
            sae_pipe = fit_sae_pipeline(
                mat, pipe['scaler'], pipe['pca'],
                n_features=sae_n_features, k=sae_k,
                n_epochs=args.sae_epochs, seed=args.seed,
            )
            sae_activation_pipes.append(sae_pipe)
        print("\nSAE fitting complete.")

    # ---- Save ---------------------------------------------------------------
    payload = {
        'centroid': centroid_pipes,
        'activation': activation_pipes,
        'embedding': embedding_pipe,
        'meta': {
            'n_collected': n_collected,
            'n_enc_layers': L_enc,
            'n_atoms': args.n_atoms,
            'n_components': args.n_components,
            'normalize_centroids': norm_c,
            'normalize_activations': norm_a,
            'seed': args.seed,
            'policy': args.policy,
            'dataset': args.dataset,
            'use_random_projection': args.use_random_projection,
            'rp_seed': args.rp_seed if args.use_random_projection else None,
            'use_sae': args.use_sae,
            'sae_n_features': args.sae_n_features if args.use_sae else None,
            'sae_k': args.sae_k if args.use_sae else None,
        },
    }
    if sae_centroid_pipes:
        payload['sae_centroid'] = sae_centroid_pipes
    if sae_activation_pipes:
        payload['sae_activation'] = sae_activation_pipes
    out_path = cache_dir / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"\nSaved to {out_path}")

    # ---- Sanity check -------------------------------------------------------
    print("\n--- Training reconstruction check (first 50 frames, mean across layers) ---")
    for name, pipes in [('centroid', centroid_pipes), ('activation', activation_pipes)]:
        errs_by_layer = []
        for l in range(L_enc):
            mat = pipes[l]['train_matrix']
            layer_errs = [reconstruction_error(pipes[l], mat[j])
                          for j in range(min(50, len(mat)))]
            errs_by_layer.append(np.mean(layer_errs))
        print(f"  {name:10s}: layer-mean recon err = "
              f"{np.mean(errs_by_layer):.4f} ± {np.std(errs_by_layer):.4f}  "
              f"(range [{min(errs_by_layer):.3f}, {max(errs_by_layer):.3f}])")
    e_errs = [reconstruction_error(embedding_pipe, embedding_pipe['train_matrix'][j])
              for j in range(min(50, len(embedding_pipe['train_matrix'])))]
    print(f"  {'embedding':10s}: mean recon err = {np.mean(e_errs):.4f} ± {np.std(e_errs):.4f}")


if __name__ == '__main__':
    main()
