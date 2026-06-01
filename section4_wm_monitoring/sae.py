"""sae.py — TopK Sparse Autoencoder for feature dictionary construction.

Implements fd6 (SAE-coded centroid goal-code cosine) and fd7 (SAE-coded
activation goal-code cosine) as strategy variants of fd4/fd5, following
the observation in Walker et al. (2026) that SAEs applied to centroids yield
sparser, more informative dictionaries than k-means / OMP.

The SAE is trained on the same PCA-projected vectors used by the OMP
dictionaries (StandardScaler → PCA → SAE), so comparisons between fd4 and
fd6 isolate the effect of the dictionary-learning algorithm, not preprocessing.

Usage (via build_feature_dictionary.py --use-sae):
    python build_feature_dictionary.py --policy pusht/lewm \
        --dataset pusht_expert_train --use-sae \
        --output pusht/feature_dicts_sae.pt
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# TopK SAE model
# ---------------------------------------------------------------------------

class TopKSAE(nn.Module):
    """Sparse Autoencoder with top-k activation constraint.

    Encoder: ReLU pre-activation, keep top-k values, zero the rest.
    Decoder: learned linear map with L2-normalised columns (dictionary atoms).
    Loss: MSE reconstruction + optional L1 sparsity.
    """

    def __init__(self, d_in: int, n_features: int, k: int = 4):
        super().__init__()
        self.k = k
        self.d_in = d_in
        self.n_features = n_features

        self.W_enc = nn.Parameter(torch.empty(d_in, n_features))
        self.b_enc = nn.Parameter(torch.zeros(n_features))
        self.W_dec = nn.Parameter(torch.empty(n_features, d_in))
        self.b_dec = nn.Parameter(torch.zeros(d_in))

        nn.init.kaiming_uniform_(self.W_enc)
        nn.init.kaiming_uniform_(self.W_dec)
        self._normalise_decoder()

    @torch.no_grad()
    def _normalise_decoder(self):
        norms = self.W_dec.data.norm(dim=1, keepdim=True).clamp(min=1e-8)
        self.W_dec.data = self.W_dec.data / norms

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., d_in) → codes: (..., n_features), exactly k nonzero."""
        pre = x @ self.W_enc + self.b_enc
        acts = F.relu(pre)
        if self.k < self.n_features:
            topk_vals, topk_idx = torch.topk(acts, k=self.k, dim=-1)
            mask = torch.zeros_like(acts)
            mask.scatter_(-1, topk_idx, 1.0)
            acts = acts * mask
        return acts

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        return codes @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor):
        codes = self.encode(x)
        recon = self.decode(codes)
        return codes, recon


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_sae(
    data: np.ndarray,
    n_features: int = 256,
    k: int = 4,
    n_epochs: int = 200,
    lr: float = 1e-3,
    batch_size: int = 256,
    l1_alpha: float = 0.0,
    device: str = 'cpu',
    seed: int = 42,
    verbose: bool = True,
) -> TopKSAE:
    """Train TopK SAE on a (N, D) float32 matrix of L2-normalised vectors.

    Returns trained SAE in eval mode on CPU.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    d_in = data.shape[1]
    sae = TopKSAE(d_in, n_features, k=k).to(device)
    X = torch.tensor(data, dtype=torch.float32, device=device)
    optim = torch.optim.Adam(sae.parameters(), lr=lr)

    N = len(X)
    rng = np.random.default_rng(seed)
    best_loss = float('inf')

    for epoch in range(n_epochs):
        perm = rng.permutation(N)
        epoch_recon = 0.0
        n_batches = 0
        for start in range(0, N, batch_size):
            idx = perm[start:start + batch_size]
            xb = X[idx]
            optim.zero_grad()
            codes, recon = sae(xb)
            recon_loss = F.mse_loss(recon, xb)
            l1_loss = codes.abs().mean()
            loss = recon_loss + l1_alpha * l1_loss
            loss.backward()
            optim.step()
            sae._normalise_decoder()
            epoch_recon += float(recon_loss)
            n_batches += 1

        epoch_loss = epoch_recon / max(n_batches, 1)
        if epoch_loss < best_loss:
            best_loss = epoch_loss

        if verbose and (epoch % 50 == 0 or epoch == n_epochs - 1):
            with torch.no_grad():
                all_codes = sae.encode(X)
                sparsity = float((all_codes > 0).float().mean())
            print(f"  Epoch {epoch:3d}/{n_epochs}  recon={epoch_loss:.6f}  "
                  f"sparsity={sparsity:.3f}  best={best_loss:.6f}", flush=True)

    return sae.cpu().eval()


# ---------------------------------------------------------------------------
# Inference helpers (called at eval time per observation)
# ---------------------------------------------------------------------------

@torch.no_grad()
def sae_encode_np(sae: TopKSAE, vec: np.ndarray) -> np.ndarray:
    """Encode a single preprocessed vector.  Returns (n_features,) float32."""
    x = torch.tensor(vec, dtype=torch.float32).unsqueeze(0)
    codes = sae.encode(x)[0]
    return codes.numpy().astype(np.float32)


def sae_code_cosine(code_a: np.ndarray, code_b: np.ndarray) -> float:
    """Cosine similarity between two SAE code vectors."""
    na = np.linalg.norm(code_a) + 1e-8
    nb = np.linalg.norm(code_b) + 1e-8
    return float(np.dot(code_a / na, code_b / nb))


def fit_sae_pipeline(
    matrix: np.ndarray,
    scaler,
    pca,
    n_features: int = 256,
    k: int = 4,
    n_epochs: int = 200,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Fit a TopK SAE on data already preprocessed by an existing scaler+PCA.

    matrix   : (N, D) L2-normalised raw representations (same as pipeline['train_matrix'])
    scaler   : fitted StandardScaler from the OMP pipeline
    pca      : fitted PCA from the OMP pipeline
    Returns dict with keys: scaler, pca, sae, n_features, k
    """
    X = scaler.transform(matrix)
    X_pca = pca.transform(X).astype(np.float32)

    if verbose:
        print(f"  SAE input: {X_pca.shape}  n_features={n_features}  k={k}")

    sae = train_sae(
        X_pca,
        n_features=n_features,
        k=k,
        n_epochs=n_epochs,
        seed=seed,
        verbose=verbose,
    )

    return {
        'scaler': scaler,
        'pca': pca,
        'sae': sae,
        'n_features': n_features,
        'k': k,
    }


def sae_encode_from_pipeline(pipeline: dict, vec: np.ndarray) -> np.ndarray:
    """Preprocess raw L2-normalised vec and encode with SAE.

    vec      : (D,) raw L2-normalised representation (centroid or activation)
    Returns  : (n_features,) float32 SAE code
    """
    x = pipeline['scaler'].transform(vec.reshape(1, -1))
    x_pca = pipeline['pca'].transform(x).astype(np.float32)[0]
    return sae_encode_np(pipeline['sae'], x_pca)
