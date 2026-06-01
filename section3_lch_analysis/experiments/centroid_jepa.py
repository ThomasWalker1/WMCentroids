"""
Planning interventions based on LCH centroids (RESULTS.md §"Planning Interventions").

Four wrapper classes, each compatible with stable_worldmodel's CEMSolver /
WorldModelPolicy evaluation infrastructure:

  Intervention 5 — CentroidCostJEPA
      Replace embedding-MSE cost with centroid-space distance.
      Requires CentroidCEMSolver (no inference_mode) so that torch.enable_grad()
      works inside get_cost for the gradient-based centroid computation.

  Intervention 6 — SubgoalJEPA
      Centroid-space subgoal generation: build a centroid atlas from precomputed
      training episodes, interpolate k waypoints between current and goal centroid,
      look up the nearest-neighbour atlas embedding for each waypoint, and optimise
      a multi-waypoint MSE objective.

  Intervention 7 — PruningCEMSolver
      Wraps CEMSolver and pre-screens each batch of candidates by their embedding
      shift under the zero action vs. the proposed first action.  Candidates whose
      shift falls below the zero-action baseline (≈0.21, Exp 4) are replaced with
      fresh random samples.

  Intervention 8 — SaliencyGoalJEPA
      Compute the pixel-space centroid saliency of the goal frame (one backward
      pass through the ViT), apply a top-k% mask to zero out uninformative pixels,
      re-encode the masked goal, and plan with standard embedding MSE.
"""

import sys
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from einops import rearrange
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV

sys.path.insert(0, str(Path(__file__).parent.parent))
from compute_centroids import (
    ViTMLPCentroidHook,
    PredictorMLPCentroidHook,
    compute_encoder_embeddings,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _load_centroid_db(db_paths):
    """
    Load precomputed centroid files.

    Files that lack 'predictor_centroids' are still loaded for the encoder
    centroid atlas (Intervention 6, 8); the predictor centroid list is filled
    with NaN tensors of the correct shape so downstream code can filter them.

    Returns
    -------
    enc_c  : (N, L_enc, 192) float32 — encoder centroids
    pred_c : (N, L_pred, 192) float32 — predictor centroids (NaN where absent)
    pixels : (N, 3, 224, 224) float32 — preprocessed pixel frames (None if absent)
    """
    enc_list, pred_list, px_list = [], [], []
    pred_shape = None   # inferred from first file that has predictor_centroids

    for p in db_paths:
        d = torch.load(p, weights_only=False, map_location="cpu")
        enc = d["centroids"].float()
        enc_list.append(enc)

        if "predictor_centroids" in d:
            pc = d["predictor_centroids"].float()
            pred_list.append(pc)
            pred_shape = pc.shape[1:]   # (L_pred, D)
        else:
            pred_list.append(None)      # placeholder; filled after all files are read

        if "pixels" in d:
            px_list.append(d["pixels"].float())

    # Fill missing predictor centroids with NaN
    if pred_shape is not None:
        for i, (enc, pc) in enumerate(zip(enc_list, pred_list)):
            if pc is None:
                pred_list[i] = torch.full((enc.shape[0], *pred_shape), float("nan"))
    else:
        # No predictor centroids at all — create all-NaN placeholder
        T_total = sum(e.shape[0] for e in enc_list)
        L, D = 6, enc_list[0].shape[-1]
        pred_list = [torch.full((e.shape[0], L, D), float("nan")) for e in enc_list]

    enc_c  = torch.cat(enc_list,  dim=0)
    pred_c = torch.cat(pred_list, dim=0)
    pixels = torch.cat(px_list,   dim=0) if px_list else None
    return enc_c, pred_c, pixels


def _fit_centroid_linear_map(enc_c, pred_c, n_pca=32, enc_layer=-1, pred_layer=5,
                             all_layers=False):
    """
    Fit a PCA + ridge-regression map from predictor centroid space to encoder
    centroid space (pred_c[t] → enc_c[t+1], as in Exp 1).

    Parameters
    ----------
    all_layers : bool
        If True, concatenate all layers into a single vector before fitting.
        Gives richer signal at the same compute cost.  If False, use the
        single (enc_layer, pred_layer) pair as in the original Exp 1 fit.

    Returns
    -------
    pca_pred  : fitted PCA on predictor centroids
    pca_enc   : fitted PCA on encoder centroids
    ridge     : fitted RidgeCV(pred_pca → enc_pca)
    r2        : EVR-weighted R² of the map (train set)
    """
    from sklearn.metrics import r2_score

    if all_layers:
        p = pred_c.flatten(1).numpy()   # (N, L_pred * D)
        e = enc_c.flatten(1).numpy()    # (N, L_enc  * D)
    else:
        p = pred_c[:, pred_layer, :].numpy()   # (N, D)
        e = enc_c[:,  enc_layer,  :].numpy()   # (N, D)

    # Remove NaN rows and align t → t+1
    valid = ~(np.isnan(p).any(axis=1) | np.isnan(e).any(axis=1))
    valid_pair = valid[:-1] & valid[1:]
    p_train = p[:-1][valid_pair]
    e_train = e[1:][valid_pair]

    # Cap n_pca at the actual number of valid samples / features
    n_pca_eff = min(n_pca, p_train.shape[0] - 1, p_train.shape[1],
                    e_train.shape[1])
    pca_pred = PCA(n_components=n_pca_eff).fit(p_train)
    pca_enc  = PCA(n_components=n_pca_eff).fit(e_train)

    X = pca_pred.transform(p_train)
    Y = pca_enc.transform(e_train)
    ridge = RidgeCV(cv=5).fit(X, Y)

    # EVR-weighted R² to match the Exp 1 metric
    Y_pred = ridge.predict(X)
    evr    = pca_enc.explained_variance_ratio_   # (n_pca_eff,)
    r2     = r2_score(Y, Y_pred, multioutput=evr)

    return pca_pred, pca_enc, ridge, r2


# ---------------------------------------------------------------------------
# Intervention 5 — CentroidCostJEPA
# ---------------------------------------------------------------------------

class CentroidCostJEPA(nn.Module):
    """
    Plan in centroid space (RESULTS.md §5).

    Cost = || pca_enc(ridge(pca_pred(c_pred_last))) − pca_enc(c_enc_goal) ||²

    where
      c_pred_last  = predictor MLP centroid at layer `pred_layer` for the
                     last prediction step (computed via hook + backward pass)
      c_enc_goal   = encoder MLP centroid at layer `enc_layer` for the goal
                     frame (computed once per planning call and cached)

    The linear map pca_pred → ridge → pca_enc is fitted from the precomputed
    centroid database at startup, reproducing the Exp 1 regression.

    Parameters
    ----------
    base_model      : loaded JEPA model
    db_paths        : list of .pt centroid files (from run_centroids.sh)
    n_pca           : PCA components for the linear map (default 32)
    enc_layer       : encoder layer whose centroid is the planning target (-1 = last)
    pred_layer      : predictor layer whose centroid is used as the proxy (5 = last)
    history_size    : predictor context window (must match training, default 3)
    """

    def __init__(
        self,
        base_model,
        db_paths,
        n_pca: int = 32,
        enc_layer: int = -1,
        pred_layer: int = 5,
        history_size: int = 3,
        joint_lambda: float = 0.0,
        all_layers: bool = False,
        centroid_chunk: int = 64,
    ):
        super().__init__()
        self.base = base_model
        self.enc_layer      = enc_layer
        self.pred_layer     = pred_layer
        self.HS             = history_size
        self.joint_lambda   = joint_lambda
        self.all_layers     = all_layers
        self.centroid_chunk = centroid_chunk

        # Fit the linear map from precomputed data
        enc_c, pred_c, _ = _load_centroid_db(db_paths)
        self.pca_pred, self.pca_enc, self.ridge, r2 = _fit_centroid_linear_map(
            enc_c, pred_c, n_pca=n_pca,
            enc_layer=enc_layer, pred_layer=pred_layer,
            all_layers=all_layers,
        )
        layer_info = ("all layers" if all_layers
                      else f"enc layer {enc_layer}, pred layer {pred_layer}")
        print(f"[CentroidCostJEPA] linear map R²={r2:.4f} ({layer_info})")

        # torch tensors for fast batch transforms
        self._pca_pred_components = torch.tensor(self.pca_pred.components_, dtype=torch.float32)
        self._pca_pred_mean       = torch.tensor(self.pca_pred.mean_,        dtype=torch.float32)
        self._pca_enc_components  = torch.tensor(self.pca_enc.components_,   dtype=torch.float32)
        self._pca_enc_mean        = torch.tensor(self.pca_enc.mean_,         dtype=torch.float32)
        self._ridge_W             = torch.tensor(self.ridge.coef_,           dtype=torch.float32)
        self._ridge_b             = torch.tensor(self.ridge.intercept_,      dtype=torch.float32)

        # Cache: goal centroid keyed by (goal_data_ptr, goal_sum)
        self._goal_cache: dict = {}

    # ---- forward / encode / rollout / criterion delegate to base model ----

    def encode(self, info):
        return self.base.encode(info)

    def predict(self, emb, act_emb):
        return self.base.predict(emb, act_emb)

    def rollout(self, info, action_sequence, history_size=3):
        return self.base.rollout(info, action_sequence, history_size=history_size)

    def criterion(self, info_dict):
        return self.base.criterion(info_dict)

    # ---- centroid helpers ----

    def _compute_enc_centroid(self, pixels):
        """
        Compute encoder MLP centroid at self.enc_layer for a batch of pixels.

        Parameters
        ----------
        pixels : (B, C, H, W) — preprocessed, on the model's device

        Returns
        -------
        (B, D) tensor on CPU
        """
        vit_model   = self.base.encoder
        vit_encoder = vit_model.encoder  # ViTEncoder with .layer

        hook   = ViTMLPCentroidHook(vit_encoder)
        pixels = pixels.detach().requires_grad_(True)

        out = vit_model(pixels, interpolate_pos_encoding=True)
        _   = out.last_hidden_state[:, 0].sum()  # retain graph for hook

        centroids = hook.cls_centroids()   # (B, L, D) — all layers, one backward pass
        hook.remove()
        if self.all_layers:
            return centroids.flatten(1).detach().cpu()           # (B, L*D)
        return centroids[:, self.enc_layer, :].detach().cpu()    # (B, D)

    def _compute_pred_centroid_one(self, emb_win, act_win):
        """
        Compute predictor MLP centroid at self.pred_layer for ONE sample.

        Parameters
        ----------
        emb_win : (H, D) on device
        act_win : (H, A) on device

        Returns
        -------
        (D,) tensor on CPU
        """
        hook = PredictorMLPCentroidHook(self.base.predictor.transformer)

        emb_in  = emb_win.detach().unsqueeze(0).requires_grad_(True)  # (1, H, D)
        act_emb = self.base.action_encoder(act_win.unsqueeze(0).detach())
        out     = self.base.predictor(emb_in, act_emb)                 # (1, H, D)
        _       = out[:, -1].sum()

        cents   = hook.token_centroids(-1)                             # (1, L, D)
        hook.remove()
        return cents[0, self.pred_layer, :].detach().cpu()             # (D,)

    def _compute_pred_centroids_batched(self, emb_ctx, act_ctx):
        """
        Compute predictor centroids for all N samples in one pass per chunk.

        Replaces the per-sample loop in get_cost: instead of N separate
        forward+autograd calls (B=1 each), we process `centroid_chunk` samples
        at a time.  PyTorch autograd.grad on a batch of size C is ~C× faster
        than C individual calls because GPU ops are amortized.

        Parameters
        ----------
        emb_ctx : (N, H, D) on device
        act_ctx : (N, H, A) on device

        Returns
        -------
        (N, L*D) CPU tensor (all_layers=True) or (N, D) CPU tensor (single layer)
        """
        N, H_sz, D_emb = emb_ctx.shape
        results = []
        for start in range(0, N, self.centroid_chunk):
            end   = min(start + self.centroid_chunk, N)
            c_emb = emb_ctx[start:end]           # (C, H, D)
            c_act = act_ctx[start:end]           # (C, H, A)
            C     = c_emb.shape[0]

            hook    = PredictorMLPCentroidHook(self.base.predictor.transformer)
            emb_in  = c_emb.detach().requires_grad_(True)
            act_emb = self.base.action_encoder(c_act.detach())   # (C, H, A_emb)
            out     = self.base.predictor(emb_in, act_emb)        # (C, H, D)
            _       = out[:, -1, :].sum()

            cents = hook.token_centroids(-1)   # (C, L, D)
            hook.remove()

            if self.all_layers:
                results.append(cents.detach().cpu().flatten(1))          # (C, L*D)
            else:
                results.append(cents[:, self.pred_layer, :].detach().cpu())  # (C, D)

        return torch.cat(results, dim=0)   # (N, L*D) or (N, D)

    def _pca_pred_transform(self, c):
        """c: (N, D) torch → (N, n_pca) projected"""
        device = c.device
        W = self._pca_pred_components.to(device)   # (n_pca, D)
        m = self._pca_pred_mean.to(device)         # (D,)
        return (c - m) @ W.T                        # (N, n_pca)

    def _map_pred_to_enc_pca(self, pred_pca):
        """pred_pca: (N, n_pca) → enc_pca (N, n_pca) via ridge"""
        device = pred_pca.device
        W = self._ridge_W.to(device)   # (n_pca, n_pca)
        b = self._ridge_b.to(device)   # (n_pca,)
        return pred_pca @ W.T + b       # (N, n_pca)

    def _pca_enc_transform(self, c):
        """c: (N, D) torch → (N, n_pca) projected"""
        device = c.device
        W = self._pca_enc_components.to(device)
        m = self._pca_enc_mean.to(device)
        return (c - m) @ W.T

    def _get_goal_centroid_enc_pca(self, goal_pixels):
        """
        Compute (or retrieve from cache) the enc-PCA projection of the goal
        frame's encoder centroid.

        Parameters
        ----------
        goal_pixels : (B, C, H, W) preprocessed pixels on device

        Returns
        -------
        (B, n_pca) torch tensor on CPU
        """
        # Cheap cache key — works within a single solve() call
        key = (goal_pixels.data_ptr(), float(goal_pixels.sum()))
        if key not in self._goal_cache:
            with torch.enable_grad():
                c_enc_goal = self._compute_enc_centroid(goal_pixels)  # (B, D) CPU
            enc_pca = self._pca_enc_transform(c_enc_goal)              # (B, n_pca) CPU
            self._goal_cache[key] = enc_pca
            # Prevent unbounded growth
            if len(self._goal_cache) > 20:
                self._goal_cache.pop(next(iter(self._goal_cache)))
        return self._goal_cache[key]

    # ---- main cost function ----

    def get_cost(self, info_dict, action_candidates):
        """
        Centroid-space planning cost.

        1. Encode goal and run rollout (no_grad, delegates to base).
        2. For each action candidate, compute predictor centroid at the last
           prediction step (requires grad → runs under torch.enable_grad()).
        3. Map through pca_pred → ridge → pca_enc and compare to the
           goal centroid in enc-PCA space.
        """
        device = next(self.base.parameters()).device

        # Move tensors to device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        # ---- extract goal pixels for centroid computation ----
        # goal is (B, S, T, C, H, W) after CEM expansion; take first sample, first frame
        goal_pixels_raw = info_dict["goal"][:, 0, 0, ...]  # (B, C, H, W)
        goal_enc_pca = self._get_goal_centroid_enc_pca(goal_pixels_raw)  # (B, n_pca)

        # ---- standard encode + rollout ----
        goal_dict = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        goal_dict["pixels"] = goal_dict["goal"]
        for k in list(goal_dict.keys()):
            if k.startswith("goal_"):
                goal_dict[k[len("goal_"):]] = goal_dict.pop(k)
        goal_dict.pop("action", None)
        goal_dict = self.base.encode(goal_dict)
        info_dict["goal_emb"] = goal_dict["emb"]
        info_dict = self.base.rollout(info_dict, action_candidates, history_size=self.HS)

        # ---- compute predictor centroid for each sample at last step ----
        pred_emb = info_dict["predicted_emb"]   # (B, S, T_pred, D)
        B, S, T_pred, D = pred_emb.shape

        # Last-step context: frames used for the final prediction
        # In rollout with horizon=5 and H=1: T_pred=6, context is indices 2:5
        ctx_start = max(0, T_pred - 1 - self.HS)
        ctx_end   = T_pred - 1
        emb_ctx   = pred_emb[:, :, ctx_start:ctx_end, :].reshape(B * S, self.HS, D)

        # Matching actions (action_candidates has horizon steps; last HS are used)
        A = action_candidates.shape[-1]
        act_ctx = action_candidates[:, :, -(self.HS):, :].reshape(B * S, self.HS, A)

        # Batch centroid computation across all samples — one forward+autograd
        # per chunk rather than one per sample.  GPU amortisation gives the
        # main speedup; all_layers gives additional signal at no extra cost.
        with torch.enable_grad():
            pred_cents_t = self._compute_pred_centroids_batched(
                emb_ctx, act_ctx
            )   # (BS, L*D) or (BS, D) CPU

        # ---- compute cost in enc-PCA space ----
        pred_pred_pca  = self._pca_pred_transform(pred_cents_t)     # (BS, n_pca)
        pred_in_encpca = self._map_pred_to_enc_pca(pred_pred_pca)   # (BS, n_pca)
        pred_in_encpca = pred_in_encpca.reshape(B, S, -1)           # (B, S, n_pca)

        goal_enc_pca = goal_enc_pca.unsqueeze(1)                    # (B, 1, n_pca)
        cost = ((pred_in_encpca - goal_enc_pca) ** 2).sum(dim=-1)   # (B, S) CPU

        if self.joint_lambda > 0.0:
            pred_last = pred_emb[:, :, -1, :]                               # (B, S, D)
            # goal_dict["emb"] is (B, D) or (B, H, D) depending on model.
            # Use pre-rollout copy (rollout expands to (B, S, D) in info_dict).
            # Squeeze any history dim to get (B, D).
            goal_emb_d = goal_dict["emb"].to(device)
            if goal_emb_d.dim() > 2:
                goal_emb_d = goal_emb_d[:, -1, :]                          # (B, D)
            emb_cost = (pred_last - goal_emb_d.unsqueeze(1)).pow(2).sum(-1) # (B, S)
            return cost.to(device) + self.joint_lambda * emb_cost

        return cost.to(device)


# ---------------------------------------------------------------------------
# Intervention 6 — SubgoalJEPA
# ---------------------------------------------------------------------------

class SubgoalJEPA(nn.Module):
    """
    Centroid-space subgoal generation (RESULTS.md §6).

    At planning time:
      1. Embed current frame and goal frame → look up their encoder centroids
         via nearest-neighbour in the centroid atlas.
      2. Linearly interpolate k waypoints between current and goal centroid.
      3. For each waypoint, retrieve the corresponding projected embedding from
         the atlas (nearest neighbour in centroid space).
      4. Optimise a multi-waypoint MSE objective: predicted embedding at step
         t_i should match waypoint_emb_i.

    Parameters
    ----------
    base_model   : loaded JEPA model
    db_paths     : list of centroid .pt files
    k            : number of intermediate waypoints (default 3)
    enc_layer    : encoder layer for centroid lookup (-1 = last)
    device       : torch device
    """

    def __init__(self, base_model, db_paths, k: int = 3, enc_layer: int = -1, device="cuda"):
        super().__init__()
        self.base      = base_model
        self.k         = k
        self.enc_layer = enc_layer
        self.device    = device

        enc_c, _, pixels = _load_centroid_db(db_paths)
        self._build_atlas(enc_c, pixels, base_model)

    def _build_atlas(self, enc_c, pixels, model):
        """
        Build centroid atlas: for each training frame store
          - enc_centroid at self.enc_layer  (N, D)
          - projected encoder embedding      (N, D_proj)
        """
        # atlas centroids — layer -1 (last encoder layer)
        c = enc_c[:, self.enc_layer, :]   # (N, D)
        valid = ~torch.isnan(c).any(dim=-1)
        self._atlas_c   = c[valid]         # (N_valid, D)
        self._valid_idx = valid.nonzero(as_tuple=True)[0]

        if pixels is not None:
            # Compute projected embeddings for the valid atlas frames
            valid_px = pixels[self._valid_idx]   # (N_valid, 3, 224, 224)
            dev = next(model.parameters()).device
            print("[SubgoalJEPA] Computing atlas embeddings …")
            embs = compute_encoder_embeddings(model, valid_px.to(dev), batch_size=32)
            self._atlas_emb = embs  # (N_valid, D_proj) on CPU
        else:
            raise ValueError("db_paths must include saved pixels (run_centroids.sh --save-pixels)")

        print(f"[SubgoalJEPA] Atlas: {self._atlas_c.shape[0]} frames, "
              f"enc-layer {self.enc_layer}, k={self.k}")

    def _nearest_centroid_emb(self, query_c):
        """
        For each query centroid, return the nearest atlas embedding.

        Parameters
        ----------
        query_c : (M, D)

        Returns
        -------
        (M, D_proj) atlas embeddings corresponding to nearest centroids
        """
        # L2 distance; works on CPU since atlas may be large
        dists = torch.cdist(query_c.cpu().float(), self._atlas_c.cpu().float())  # (M, N)
        idx   = dists.argmin(dim=-1)                                             # (M,)
        return self._atlas_emb[idx]                                              # (M, D_proj)

    def _centroid_from_emb(self, query_emb):
        """
        For each query embedding, return the nearest atlas centroid.

        Parameters
        ----------
        query_emb : (M, D_proj) CPU

        Returns
        -------
        (M, D_cent) atlas centroids corresponding to nearest embeddings
        """
        dists = torch.cdist(query_emb.cpu().float(), self._atlas_emb.cpu().float())  # (M, N)
        idx   = dists.argmin(dim=-1)                                                  # (M,)
        return self._atlas_c[idx]                                                      # (M, D_cent)

    def _embed_pixels(self, pixels):
        """pixels: (B, C, H, W) → projected embeddings (B, D_proj) on CPU"""
        dev = next(self.base.parameters()).device
        with torch.no_grad():
            out  = self.base.encoder(pixels.to(dev), interpolate_pos_encoding=True)
            cls  = out.last_hidden_state[:, 0]
            embs = self.base.projector(cls)
        return embs.cpu()

    def _approx_centroid_via_atlas(self, pixels):
        """
        Approximate the encoder centroid of `pixels` by finding the nearest
        atlas frame in embedding space and returning that frame's centroid.

        pixels : (B, C, H, W)  →  (B, D) centroid approximation
        """
        embs = self._embed_pixels(pixels)           # (B, D_proj)
        dists = torch.cdist(embs.float(), self._atlas_emb.cpu().float())  # (B, N)
        idx   = dists.argmin(dim=-1)                # (B,)
        return self._atlas_c[idx]                   # (B, D)

    # ---- delegate most JEPA methods to base ----

    def encode(self, info):
        return self.base.encode(info)

    def predict(self, emb, act_emb):
        return self.base.predict(emb, act_emb)

    def rollout(self, info, action_sequence, history_size=3):
        return self.base.rollout(info, action_sequence, history_size=history_size)

    # ---- multi-waypoint criterion ----

    def criterion(self, info_dict):
        """
        Multi-waypoint cost in centroid space.

        For each of k evenly-spaced predicted timesteps, the predicted embedding
        is mapped to its nearest atlas centroid via NN lookup, then compared to
        the corresponding interpolated centroid waypoint.  This avoids the double
        NN approximation of the old embedding-waypoint approach.
        """
        pred_emb   = info_dict["predicted_emb"]   # (B, S, T_pred, D_emb)
        B, S, T, D = pred_emb.shape

        waypoint_centroids = info_dict.get("_waypoint_centroids")   # (B, k, D_cent) on device
        if waypoint_centroids is None:
            return self.base.criterion(info_dict)

        k = waypoint_centroids.shape[1]
        t_indices = [min(int((i + 1) * T / (k + 1)), T - 1) for i in range(k)]
        t_indices[-1] = T - 1

        cost = torch.zeros(B, S, device=pred_emb.device)
        for j, t_idx in enumerate(t_indices):
            p_flat = pred_emb[:, :, t_idx, :].reshape(B * S, D).detach().cpu()  # (BS, D_emb)
            # Atlas NN: predicted embedding → nearest centroid
            pred_cent = self._centroid_from_emb(p_flat)               # (BS, D_cent) CPU
            pred_cent = pred_cent.to(pred_emb.device).reshape(B, S, -1)
            w = waypoint_centroids[:, j, :].unsqueeze(1)              # (B, 1, D_cent)
            cost = cost + (pred_cent - w.expand_as(pred_cent)).pow(2).sum(-1)
        return cost / k

    def get_cost(self, info_dict, action_candidates):
        """
        Build centroid waypoints, attach them to info_dict, then run standard
        rollout + multi-waypoint criterion.
        """
        device = next(self.base.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        # ---- current and goal approximate centroids ----
        current_px = info_dict["pixels"][:, 0, 0, ...]   # (B, C, H, W)
        goal_px    = info_dict["goal"][:, 0, 0, ...]      # (B, C, H, W)

        c_current = self._approx_centroid_via_atlas(current_px)   # (B, D)
        c_goal    = self._approx_centroid_via_atlas(goal_px)       # (B, D)

        # ---- interpolate k waypoints ----
        # waypoints[0] = closest to goal / farthest from current → reverse so
        # later waypoints are closer to goal
        alphas = torch.linspace(1 / (self.k + 1), self.k / (self.k + 1), self.k)
        waypoints_c = []
        for a in alphas:
            wc = c_current + a * (c_goal - c_current)   # (B, D)
            waypoints_c.append(wc)
        waypoints_c = torch.stack(waypoints_c, dim=1)   # (B, k, D)

        # Pass centroid waypoints directly — criterion does atlas NN at evaluation time
        # to avoid the double NN approximation (centroid→emb→cost) of the old approach.
        B = waypoints_c.shape[0]
        info_dict["_waypoint_centroids"] = waypoints_c.to(device)   # (B, k, D_cent)

        # ---- encode goal (for rollout) ----
        goal_dict = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        goal_dict["pixels"] = goal_dict["goal"]
        for k in list(goal_dict.keys()):
            if k.startswith("goal_"):
                goal_dict[k[len("goal_"):]] = goal_dict.pop(k)
        goal_dict.pop("action", None)
        goal_dict = self.base.encode(goal_dict)
        info_dict["goal_emb"] = goal_dict["emb"]

        info_dict = self.base.rollout(info_dict, action_candidates)
        cost = self.criterion(info_dict)
        info_dict.pop("_waypoint_centroids", None)
        return cost


# ---------------------------------------------------------------------------
# Intervention 7 — PruningCEMSolver
# ---------------------------------------------------------------------------

class PruningCEMSolver:
    """
    CEM solver that pre-screens candidates by embedding shift (Exp 4 §7).

    Before each CEM iteration's full rollout, a single forward pass computes
    the first-step predictor output under (a) the proposed action and (b) the
    zero action.  Candidates whose shift is below `prune_threshold` times the
    zero-action baseline are discarded and replaced with fresh random samples.

    Parameters
    ----------
    model            : JEPA-compatible model with `get_cost` and `rollout`
    prune_threshold  : candidates with shift < threshold × zero_shift_baseline
                       are pruned (default 0.9 → keep if shift > 0.9 × baseline)
    zero_shift_base  : expected embedding shift for zero action (Exp 4: ~0.21)
    history_size     : predictor context window
    All other kwargs : forwarded to CEMSolver
    """

    def __init__(
        self,
        model,
        prune_threshold: float = 0.9,
        zero_shift_base: float = 0.21,
        history_size: int = 3,
        batch_size: int = 1,
        num_samples: int = 300,
        var_scale: float = 1.0,
        n_steps: int = 30,
        topk: int = 30,
        device: str = "cuda",
        seed: int = 1234,
    ):
        self.model          = model
        self.prune_threshold = prune_threshold
        self.zero_shift_base = zero_shift_base
        self.HS             = history_size
        self.batch_size     = batch_size
        self.num_samples    = num_samples
        self.var_scale      = var_scale
        self.n_steps        = n_steps
        self.topk           = topk
        self.device         = device
        self.torch_gen      = torch.Generator(device=device).manual_seed(seed)

    def configure(self, *, action_space, n_envs, config):
        import numpy as np
        self._action_space = action_space
        self._n_envs       = n_envs
        self._config       = config
        self._action_dim   = int(np.prod(action_space.shape[1:])) * config.action_block

    @property
    def n_envs(self):
        return self._n_envs

    @property
    def action_dim(self):
        return self._action_dim

    @property
    def horizon(self):
        return self._config.horizon

    def __call__(self, *args, **kwargs):
        return self.solve(*args, **kwargs)

    def init_action_distrib(self, actions=None):
        var = self.var_scale * torch.ones([self.n_envs, self.horizon, self.action_dim])
        mean = torch.zeros([self.n_envs, 0, self.action_dim]) if actions is None else actions
        remaining = self.horizon - mean.shape[1]
        if remaining > 0:
            new_mean = torch.zeros([self.n_envs, remaining, self.action_dim])
            mean = torch.cat([mean, new_mean.to(mean.device)], dim=1)
        return mean, var

    def _embedding_shift(self, candidates):
        """
        Measure action-embedding distance from zero-action for each candidate's first step.

        candidates : (B, S, H, A)
        Returns    : (B, S) shift magnitudes
        """
        B, S, H, A = candidates.shape
        first_act = candidates[:, :, 0, :].reshape(B * S, A)
        zero_act  = torch.zeros_like(first_act)
        with torch.no_grad():
            ae_real = self.model.extra_encoders['action'](first_act)
            ae_zero = self.model.extra_encoders['action'](zero_act)
        return (ae_real - ae_zero).norm(dim=-1).reshape(B, S)

    @torch.no_grad()
    def solve(self, info_dict, init_action=None):
        start_time = time.time()

        mean, var = self.init_action_distrib(init_action)
        mean = mean.to(self.device)
        var  = var.to(self.device)

        total_envs = self.n_envs

        outputs = {"costs": []}
        total_pruned = 0
        total_candidates = 0

        for start_idx in range(0, total_envs, self.batch_size):
            end_idx    = min(start_idx + self.batch_size, total_envs)
            current_bs = end_idx - start_idx

            batch_mean = mean[start_idx:end_idx]
            batch_var  = var[start_idx:end_idx]

            expanded_infos = {}
            for k, v in info_dict.items():
                v_batch = v[start_idx:end_idx]
                if torch.is_tensor(v):
                    v_batch = v_batch.unsqueeze(1)
                    v_batch = v_batch.expand(
                        current_bs, self.num_samples, *v_batch.shape[2:]
                    )
                expanded_infos[k] = v_batch

            final_batch_cost = None

            for step in range(self.n_steps):
                A = self.action_dim
                candidates = torch.randn(
                    current_bs, self.num_samples, self.horizon, A,
                    generator=self.torch_gen, device=self.device,
                )
                candidates = candidates * batch_var.unsqueeze(1) + batch_mean.unsqueeze(1)
                candidates[:, 0] = batch_mean

                # ---- embedding-shift pruning ----
                threshold = self.prune_threshold * self.zero_shift_base
                try:
                    shifts     = self._embedding_shift(candidates)  # (current_bs, num_samples)
                    prune_mask = shifts < threshold
                    n_prune    = int(prune_mask.sum().item())
                    n_total    = prune_mask.numel()
                    total_pruned     += n_prune
                    total_candidates += n_total
                    if n_prune > 0:
                        new_cands = torch.randn(
                            n_prune, self.horizon, A,
                            generator=self.torch_gen, device=self.device,
                        )
                        candidates[prune_mask] = new_cands
                except Exception:
                    pass

                current_info = expanded_infos.copy()
                costs = self.model.get_cost(current_info, candidates)

                topk_vals, topk_inds = torch.topk(costs, k=self.topk, dim=1, largest=False)
                batch_indices = torch.arange(current_bs, device=self.device).unsqueeze(1).expand(-1, self.topk)
                topk_candidates = candidates[batch_indices, topk_inds]
                batch_mean = topk_candidates.mean(dim=1)
                batch_var  = topk_candidates.std(dim=1)
                final_batch_cost = topk_vals.mean(dim=1).cpu().tolist()

            mean[start_idx:end_idx] = batch_mean
            var[start_idx:end_idx]  = batch_var
            outputs["costs"].extend(final_batch_cost)

        outputs["actions"] = mean.detach().cpu()
        outputs["mean"]    = [mean.detach().cpu()]
        outputs["var"]     = [var.detach().cpu()]

        prune_frac = total_pruned / total_candidates if total_candidates > 0 else 0.0
        outputs["prune_stats"] = {
            "total_pruned":     total_pruned,
            "total_candidates": total_candidates,
            "prune_fraction":   prune_frac,
        }
        elapsed = time.time() - start_time
        print(
            f"PruningCEM solve time: {elapsed:.4f} s  |  "
            f"pruned {total_pruned}/{total_candidates} "
            f"({100*prune_frac:.1f}%)"
        )
        return outputs


# ---------------------------------------------------------------------------
# Intervention 8 — SaliencyGoalJEPA
# ---------------------------------------------------------------------------

class SaliencyGoalJEPA(nn.Module):
    """
    Centroid saliency for robust goal specification (RESULTS.md §8).

    The pixel-space centroid saliency of the goal frame identifies which regions
    drive the encoder's local-expert selection.  A top-k% mask is applied to
    zero out low-saliency (background) pixels before the goal is encoded; the
    resulting "saliency-masked goal embedding" is used in standard embedding MSE.

    Parameters
    ----------
    base_model      : loaded JEPA model
    saliency_top_k  : fraction of pixels to KEEP (high-saliency), default 0.30
    n_smooth        : SmoothGrad samples to average (0 = raw gradient)
    noise_std       : noise std as fraction of [0,1] range for SmoothGrad
    """

    def __init__(
        self,
        base_model,
        saliency_top_k: float = 0.30,
        n_smooth: int = 0,
        noise_std: float = 0.15,
    ):
        super().__init__()
        self.base          = base_model
        self.saliency_top_k = saliency_top_k
        self.n_smooth      = n_smooth
        self.noise_std     = noise_std

        # Cache: keyed by (data_ptr, checksum)
        self._mask_cache: dict = {}

    # ---- delegate most JEPA methods to base ----

    def encode(self, info):
        return self.base.encode(info)

    def predict(self, emb, act_emb):
        return self.base.predict(emb, act_emb)

    def rollout(self, info, action_sequence, history_size=3):
        return self.base.rollout(info, action_sequence, history_size=history_size)

    def criterion(self, info_dict):
        return self.base.criterion(info_dict)

    # ---- saliency helpers ----

    def _compute_saliency(self, pixels):
        """
        Pixel-space centroid saliency: L2 norm of gradient of CLS-output sum
        w.r.t. pixel input.  Optionally averaged over n_smooth noisy copies.

        Parameters
        ----------
        pixels : (B, C, H, W) on device

        Returns
        -------
        (B, H, W) saliency map (unsigned, on CPU)
        """
        vit = self.base.encoder

        def _single_pass(px):
            px_leaf = px.detach().requires_grad_(True)
            out     = vit(px_leaf, interpolate_pos_encoding=True)
            _       = out.last_hidden_state[:, 0].sum()
            grad    = torch.autograd.grad(
                outputs=out.last_hidden_state[:, 0].sum(),
                inputs=px_leaf,
                create_graph=False,
            )[0]                                   # (B, C, H, W)
            return grad.detach()

        with torch.enable_grad():
            if self.n_smooth <= 1:
                grad = _single_pass(pixels)
            else:
                grads = []
                for _ in range(self.n_smooth):
                    noise = torch.randn_like(pixels) * self.noise_std
                    grads.append(_single_pass(pixels + noise))
                grad = torch.stack(grads, dim=0).mean(dim=0)   # (B, C, H, W)

        # L2 norm across colour channels → (B, H, W)
        sal = grad.norm(dim=1).cpu()
        return sal

    def _saliency_mask(self, pixels):
        """
        Return a binary (0/1) spatial mask keeping top-k% of pixels by saliency.

        Parameters
        ----------
        pixels : (B, C, H, W) on device

        Returns
        -------
        (B, 1, H, W) float mask on the same device as pixels
        """
        key = (pixels.data_ptr(), float(pixels.sum()))
        if key not in self._mask_cache:
            sal = self._compute_saliency(pixels)       # (B, H, W) CPU
            B, H, W = sal.shape
            flat   = sal.view(B, -1)                   # (B, H*W)
            thresh = flat.quantile(1.0 - self.saliency_top_k, dim=-1, keepdim=True)
            mask   = (flat >= thresh).view(B, 1, H, W).float()
            self._mask_cache[key] = mask
            if len(self._mask_cache) > 20:
                self._mask_cache.pop(next(iter(self._mask_cache)))
        return self._mask_cache[key].to(pixels.device)

    # ---- main cost function ----

    def get_cost(self, info_dict, action_candidates):
        """
        Saliency-masked goal: apply the mask to goal pixels, re-encode, then
        plan with standard embedding MSE.
        """
        device = next(self.base.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        # goal pixels: (B, S, T, C, H, W) → (B, C, H, W) for mask computation
        goal_px_raw = info_dict["goal"][:, 0, 0, ...]   # (B, C, H, W)
        mask        = self._saliency_mask(goal_px_raw)  # (B, 1, H, W) on device

        # Apply mask to ALL goal pixels in info_dict
        # info_dict["goal"] is (B, S, T, C, H, W)
        B, S_full, T_g, C, H_px, W_px = info_dict["goal"].shape
        mask_exp = mask.view(B, 1, 1, 1, H_px, W_px).expand_as(info_dict["goal"])
        info_dict["goal"] = info_dict["goal"] * mask_exp

        # Also mask the pixel copy used for goal encoding
        # ---- standard get_cost logic from JEPA ----
        goal_dict = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        goal_dict["pixels"] = goal_dict["goal"]
        for k in list(goal_dict.keys()):
            if k.startswith("goal_"):
                goal_dict[k[len("goal_"):]] = goal_dict.pop(k)
        goal_dict.pop("action", None)
        goal_dict = self.base.encode(goal_dict)
        info_dict["goal_emb"] = goal_dict["emb"]
        info_dict = self.base.rollout(info_dict, action_candidates)
        return self.base.criterion(info_dict)


# ---------------------------------------------------------------------------
# Intervention 8 (revised) — CentroidInputJEPA
# ---------------------------------------------------------------------------

class CentroidInputJEPA(nn.Module):
    """
    Int 8 (revised): minimize encoder centroid distance between predicted and goal.

    Rather than applying a saliency mask and re-encoding the goal (which pushes
    the encoder OOD), this variant computes encoder centroids directly:
      - Goal centroid:      atlas NN from goal embedding  (no backward pass needed)
      - Predicted centroid: atlas NN from predicted embedding at the final step

    The encoder centroid already focuses on task-relevant pixels (Exp 6), so no
    explicit mask is required.  All computations are gradient-free; the standard
    CEMSolver can be used.

    Parameters
    ----------
    base_model  : loaded JEPA model
    db_paths    : centroid .pt files with saved pixels
    enc_layer   : encoder layer for centroid atlas (-1 = last)
    device      : torch device string
    """

    def __init__(self, base_model, db_paths, enc_layer: int = -1, device: str = "cuda"):
        super().__init__()
        self.base      = base_model
        self.enc_layer = enc_layer
        self.device    = device

        enc_c, _, pixels = _load_centroid_db(db_paths)
        self._build_atlas(enc_c, pixels, base_model)
        self._goal_centroid_cache: dict = {}

    def _build_atlas(self, enc_c, pixels, model):
        c     = enc_c[:, self.enc_layer, :]             # (N, D_cent)
        valid = ~torch.isnan(c).any(dim=-1)
        self._atlas_c   = c[valid]                       # (N_valid, D_cent)
        self._valid_idx = valid.nonzero(as_tuple=True)[0]

        if pixels is None:
            raise ValueError("db_paths must include saved pixels (run_centroids.sh --save-pixels)")
        valid_px = pixels[self._valid_idx]               # (N_valid, 3, H, W)
        dev      = next(model.parameters()).device
        print("[CentroidInputJEPA] Computing atlas embeddings …")
        embs = compute_encoder_embeddings(model, valid_px.to(dev), batch_size=32)
        self._atlas_emb = embs                           # (N_valid, D_emb) on CPU
        print(f"[CentroidInputJEPA] Atlas: {self._atlas_c.shape[0]} frames, "
              f"enc-layer {self.enc_layer}")

    def _centroid_from_emb(self, query_emb):
        """query_emb: (M, D_emb) CPU → (M, D_cent) nearest atlas centroid"""
        dists = torch.cdist(query_emb.float(), self._atlas_emb.cpu().float())  # (M, N)
        idx   = dists.argmin(dim=-1)
        return self._atlas_c[idx]                                               # (M, D_cent)

    def _embed_pixels(self, pixels):
        """pixels: (B, C, H, W) on device → (B, D_emb) CPU"""
        dev = next(self.base.parameters()).device
        with torch.no_grad():
            out  = self.base.encoder(pixels.to(dev), interpolate_pos_encoding=True)
            cls  = out.last_hidden_state[:, 0]
            embs = self.base.projector(cls)
        return embs.cpu()

    # ---- delegate ----
    def encode(self, info):              return self.base.encode(info)
    def predict(self, emb, act_emb):    return self.base.predict(emb, act_emb)
    def rollout(self, info, action_sequence, history_size=3):
        return self.base.rollout(info, action_sequence, history_size=history_size)
    def criterion(self, info_dict):     return self.base.criterion(info_dict)

    def get_cost(self, info_dict, action_candidates):
        device = next(self.base.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        # ---- goal centroid via atlas NN (cached) ----
        goal_px = info_dict["goal"][:, 0, 0, ...]   # (B, C, H, W)
        key = (goal_px.data_ptr(), float(goal_px.sum()))
        if key not in self._goal_centroid_cache:
            goal_emb  = self._embed_pixels(goal_px)            # (B, D_emb) CPU
            goal_cent = self._centroid_from_emb(goal_emb)      # (B, D_cent) CPU
            self._goal_centroid_cache[key] = goal_cent
            if len(self._goal_centroid_cache) > 20:
                self._goal_centroid_cache.pop(next(iter(self._goal_centroid_cache)))
        goal_cent = self._goal_centroid_cache[key]             # (B, D_cent) CPU

        # ---- standard encode + rollout ----
        goal_dict = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        goal_dict["pixels"] = goal_dict["goal"]
        for k in list(goal_dict.keys()):
            if k.startswith("goal_"):
                goal_dict[k[len("goal_"):]] = goal_dict.pop(k)
        goal_dict.pop("action", None)
        goal_dict = self.base.encode(goal_dict)
        info_dict["goal_emb"] = goal_dict["emb"]
        info_dict = self.base.rollout(info_dict, action_candidates)

        # ---- predicted centroid via atlas NN ----
        pred_emb = info_dict["predicted_emb"]        # (B, S, T, D_emb)
        B, S, T, D = pred_emb.shape
        pred_last = pred_emb[:, :, -1, :].reshape(B * S, D).detach().cpu()  # (BS, D_emb)
        pred_cent = self._centroid_from_emb(pred_last)                        # (BS, D_cent)
        pred_cent = pred_cent.reshape(B, S, -1).to(device)                    # (B, S, D_cent)

        goal_cent_exp = goal_cent.unsqueeze(1).to(device)                     # (B, 1, D_cent)
        cost = (pred_cent - goal_cent_exp).pow(2).sum(-1)                     # (B, S)
        return cost


# ---------------------------------------------------------------------------
# No-inference-mode CEM (needed for Interventions 5 and 8)
# ---------------------------------------------------------------------------

class CentroidCEMSolver:
    """
    A drop-in replacement for stable_worldmodel.solver.CEMSolver that uses
    torch.no_grad() instead of torch.inference_mode(), allowing torch.enable_grad()
    to work inside get_cost for gradient-based centroid computation.

    All parameters are identical to CEMSolver.
    """

    def __init__(
        self,
        model,
        batch_size: int = 1,
        num_samples: int = 300,
        var_scale: float = 1.0,
        n_steps: int = 30,
        topk: int = 30,
        device: str = "cuda",
        seed: int = 1234,
    ):
        self.model       = model
        self.batch_size  = batch_size
        self.var_scale   = var_scale
        self.num_samples = num_samples
        self.n_steps     = n_steps
        self.topk        = topk
        self.device      = device
        self.torch_gen   = torch.Generator(device=device).manual_seed(seed)

    def configure(self, *, action_space, n_envs, config):
        import numpy as np
        self._action_space = action_space
        self._n_envs       = n_envs
        self._config       = config
        self._action_dim   = int(np.prod(action_space.shape[1:])) * config.action_block

    @property
    def n_envs(self):
        return self._n_envs

    @property
    def action_dim(self):
        return self._action_dim

    @property
    def horizon(self):
        return self._config.horizon

    def __call__(self, *args, **kwargs):
        return self.solve(*args, **kwargs)

    def init_action_distrib(self, actions=None):
        var = self.var_scale * torch.ones([self.n_envs, self.horizon, self.action_dim])
        mean = torch.zeros([self.n_envs, 0, self.action_dim]) if actions is None else actions
        remaining = self.horizon - mean.shape[1]
        if remaining > 0:
            new_mean = torch.zeros([self.n_envs, remaining, self.action_dim])
            mean = torch.cat([mean, new_mean.to(mean.device)], dim=1)
        return mean, var

    @torch.no_grad()
    def solve(self, info_dict, init_action=None):
        start_time = time.time()

        outputs = {"costs": [], "mean": [], "var": []}
        mean, var = self.init_action_distrib(init_action)
        mean = mean.to(self.device)
        var  = var.to(self.device)

        total_envs = self.n_envs

        for start_idx in range(0, total_envs, self.batch_size):
            end_idx    = min(start_idx + self.batch_size, total_envs)
            current_bs = end_idx - start_idx

            batch_mean = mean[start_idx:end_idx]
            batch_var  = var[start_idx:end_idx]

            expanded_infos = {}
            for k, v in info_dict.items():
                v_batch = v[start_idx:end_idx]
                if torch.is_tensor(v):
                    v_batch = v_batch.unsqueeze(1)
                    v_batch = v_batch.expand(
                        current_bs, self.num_samples, *v_batch.shape[2:]
                    )
                expanded_infos[k] = v_batch

            final_batch_cost = None

            for step in range(self.n_steps):
                candidates = torch.randn(
                    current_bs, self.num_samples, self.horizon, self.action_dim,
                    generator=self.torch_gen, device=self.device,
                )
                candidates = candidates * batch_var.unsqueeze(1) + batch_mean.unsqueeze(1)
                candidates[:, 0] = batch_mean

                current_info = expanded_infos.copy()

                # get_cost may use torch.enable_grad() internally
                costs = self.model.get_cost(current_info, candidates)

                topk_vals, topk_inds = torch.topk(costs, k=self.topk, dim=1, largest=False)
                batch_indices = torch.arange(current_bs, device=self.device).unsqueeze(1).expand(-1, self.topk)
                topk_candidates = candidates[batch_indices, topk_inds]
                batch_mean = topk_candidates.mean(dim=1)
                batch_var  = topk_candidates.std(dim=1)
                final_batch_cost = topk_vals.mean(dim=1).cpu().tolist()

            mean[start_idx:end_idx] = batch_mean
            var[start_idx:end_idx]  = batch_var
            outputs["costs"].extend(final_batch_cost)

        outputs["actions"] = mean.detach().cpu()
        outputs["mean"]    = [mean.detach().cpu()]
        outputs["var"]     = [var.detach().cpu()]

        print(f"CentroidCEM solve time: {time.time() - start_time:.4f} s")
        return outputs
