"""eval_feature_dict.py

Evaluation with feature-dictionary-based diagnostics.  Uses the dictionary
built by build_feature_dictionary.py (centroid, activation, embedding pipelines)
to compute per-step reconstruction errors and goal-alignment scores.

Metrics (FD1–FD5):

  FD1  centroid_recon_err   — L2 reconstruction error of the obs LCH centroid
                              in the training centroid dictionary.  High error
                              means this observation's centroid profile is OOD
                              relative to the training distribution.

  FD2  activation_recon_err — Same for the encoder CLS activation (standard
                              baseline).  Compared to FD1 to test whether
                              centroid-based dictionaries outperform activation
                              dictionaries as failure predictors.

  FD3  embedding_recon_err  — Same for the projected encoder embedding (the
                              representation actually fed to the predictor).

  FD4  centroid_goal_code_cos — Cosine similarity between the obs sparse code
                                and the goal sparse code in centroid feature
                                space.  Measures goal-alignment in the learned
                                feature basis rather than in raw centroid space.

  FD5  activation_goal_code_cos — Same for activations.

All FD metrics are compared against the established baselines (emb_cost,
pred_L0_cos, calib_L0_cos from E5) to assess whether dictionary-based features
add information beyond existing signals.

Usage:
    # Build the dictionary first:
    python build_feature_dictionary.py

    # Then run evaluation:
    python eval_feature_dict.py --config-name=pusht policy=pusht/lewm solver=cem \\
        "plan_config.horizon=5" "plan_config.action_block=5" \\
        "eval.num_eval=100" "eval.goal_offset_steps=25" \\
        "output.filename=pusht/feature_dict_indist.txt"

    python eval_feature_dict.py --config-name=pusht policy=pusht/lewm solver=cem \\
        "plan_config.horizon=10" "plan_config.action_block=5" \\
        "eval.num_eval=100" "eval.goal_offset_steps=75" \\
        "output.filename=pusht/feature_dict_ood.txt"
"""

import os

os.environ["MUJOCO_GL"] = "osmesa"
os.environ.setdefault("STABLEWM_HOME", str(Path.home() / ".stable-wm"))

import time
from collections import defaultdict
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from sklearn.metrics import roc_auc_score
import stable_worldmodel as swm

from centroids import load_model, ViTMLPCentroidHook, PredictorMLPCentroidHook, make_random_projections
from eval_planning_diagnostic import (
    DiagnosticJEPA,
    img_transform,
    get_dataset,
    get_episodes_length,
    _resolve_ckpt,
    _spearman,
)
from eval_new_experiments import (
    ExtendedDiagnosticJEPA,
    _build_ext_arrays,
    _step_stats,
    analyse_extended,
    _resolve_ckpt_local,
)
from build_feature_dictionary import (
    compute_centroids_single,
    compute_activations_single,
    compute_projected_embedding,
    sparse_code,
    reconstruction_error,
    code_cosine,
    stage_assign,
)
from sae import sae_encode_from_pipeline, sae_code_cosine

_HISTORY_SIZE = 3

_DEFAULT_DICT_PATH = "{dataset_name}/feature_dicts.pt"


# ---------------------------------------------------------------------------
# DictionaryDiagnosticJEPA
# ---------------------------------------------------------------------------

class DictionaryDiagnosticJEPA(ExtendedDiagnosticJEPA):
    """
    Extends ExtendedDiagnosticJEPA (E1–E5) with FD1–FD5 feature dictionary
    metrics using per-layer CLS-token dictionaries.

    Log fields added per planning step:
        centroid_recon_err              : float  mean across layers (FD1)
        centroid_recon_err_per_layer    : list[float]
        activation_recon_err            : float  mean across layers (FD2)
        activation_recon_err_per_layer  : list[float]
        embedding_recon_err             : float  (FD3)
        centroid_goal_code_cos          : float  mean across layers (FD4)
        centroid_goal_code_cos_per_layer: list[float]
        activation_goal_code_cos        : float  mean across layers (FD5)
        activation_goal_code_cos_per_layer: list[float]
    """

    def __init__(
        self,
        jepa,
        feature_dicts: dict,
        cem_n_steps: int = 30,
        receding_steps_per_ep: int = 10,
    ):
        super().__init__(jepa, cem_n_steps, receding_steps_per_ep)
        self._fd = feature_dicts
        meta = feature_dicts.get('meta', {})
        self._n_enc_layers: int = meta.get('n_enc_layers', len(feature_dicts['centroid']))
        self._norm_c: bool = meta.get('normalize_centroids', True)
        self._norm_a: bool = meta.get('normalize_activations', True)
        self._has_stages: bool = 'kmeans' in feature_dicts['centroid'][0]
        self._has_sae: bool = 'sae_centroid' in feature_dicts
        # Cache goal representations per fingerprint (fp → (L, D) array)
        self._goal_centroid_layers: dict[str, np.ndarray] = {}
        self._goal_activation_layers: dict[str, np.ndarray] = {}
        self._goal_embedding: dict[str, np.ndarray] = {}
        # SAE goal code cache (fp → list of (n_features,) arrays, one per layer)
        self._goal_sae_centroid_codes: dict[str, list] = {}
        self._goal_sae_activation_codes: dict[str, list] = {}

    # ------------------------------------------------------------------
    # Representation helpers
    # ------------------------------------------------------------------

    def _obs_representations(self, info_dict: dict) -> dict | None:
        obs_pixels = self._extract_pixels(info_dict, "pixels")
        if obs_pixels is None:
            return None
        device = next(self.parameters()).device
        obs_pixels = obs_pixels.to(device)

        # (L, D) per-layer CLS vectors, L2-normalised as during build
        c_layers = compute_centroids_single(self.encoder, obs_pixels, normalize=self._norm_c)
        a_layers = compute_activations_single(self.encoder, obs_pixels, normalize=self._norm_a)

        ctx_raw = info_dict["emb"]
        ctx_emb = ctx_raw[:, 0] if ctx_raw.ndim == 4 else ctx_raw
        embedding_vec = ctx_emb[0, -1, :].detach().cpu().float().numpy()

        return {'centroid': c_layers, 'activation': a_layers, 'embedding': embedding_vec}

    def _goal_representations(self, info_dict: dict, fp: str) -> dict | None:
        if fp in self._goal_centroid_layers:
            return {
                'centroid': self._goal_centroid_layers[fp],
                'activation': self._goal_activation_layers[fp],
                'embedding': self._goal_embedding[fp],
            }

        goal_pixels = self._extract_pixels(info_dict, "goal")
        if goal_pixels is None:
            return None
        device = next(self.parameters()).device
        goal_pixels = goal_pixels.to(device)

        c_layers = compute_centroids_single(self.encoder, goal_pixels, normalize=self._norm_c)
        a_layers = compute_activations_single(self.encoder, goal_pixels, normalize=self._norm_a)

        goal_emb_raw = info_dict["goal_emb"]
        e_vec = goal_emb_raw.reshape(goal_emb_raw.shape[0], -1, goal_emb_raw.shape[-1])
        e_vec = e_vec[0, -1, :].detach().cpu().float().numpy()

        self._goal_centroid_layers[fp] = c_layers
        self._goal_activation_layers[fp] = a_layers
        self._goal_embedding[fp] = e_vec

        return {'centroid': c_layers, 'activation': a_layers, 'embedding': e_vec}

    # ------------------------------------------------------------------
    # Override _log_step
    # ------------------------------------------------------------------

    def _log_step(self, info_dict: dict, cost: torch.Tensor) -> None:
        super()._log_step(info_dict, cost)
        entry = self._log[-1]
        fp = entry["fingerprint"]
        L = self._n_enc_layers

        nan_fd = {
            "centroid_recon_err": float("nan"),
            "centroid_recon_err_per_layer": [float("nan")] * L,
            "activation_recon_err": float("nan"),
            "activation_recon_err_per_layer": [float("nan")] * L,
            "embedding_recon_err": float("nan"),
            "centroid_goal_code_cos": float("nan"),
            "centroid_goal_code_cos_per_layer": [float("nan")] * L,
            "activation_goal_code_cos": float("nan"),
            "activation_goal_code_cos_per_layer": [float("nan")] * L,
            "sae_centroid_goal_code_cos": float("nan"),
            "sae_centroid_goal_code_cos_per_layer": [float("nan")] * L,
            "sae_activation_goal_code_cos": float("nan"),
            "sae_activation_goal_code_cos_per_layer": [float("nan")] * L,
        }

        obs_reps = self._obs_representations(info_dict)
        if obs_reps is None:
            entry.update(nan_fd)
            return

        goal_reps = self._goal_representations(info_dict, fp)
        if goal_reps is None:
            entry.update(nan_fd)
            return

        # FD1: per-layer centroid reconstruction error
        fd1 = [reconstruction_error(self._fd['centroid'][l], obs_reps['centroid'][l])
               for l in range(L)]
        entry["centroid_recon_err"] = float(np.mean(fd1))
        entry["centroid_recon_err_per_layer"] = fd1

        # FD2: per-layer activation reconstruction error
        fd2 = [reconstruction_error(self._fd['activation'][l], obs_reps['activation'][l])
               for l in range(L)]
        entry["activation_recon_err"] = float(np.mean(fd2))
        entry["activation_recon_err_per_layer"] = fd2

        # FD3: embedding reconstruction error (single pipeline)
        entry["embedding_recon_err"] = reconstruction_error(
            self._fd["embedding"], obs_reps["embedding"]
        )

        # FD4: per-layer centroid goal code cosine
        fd4 = [
            code_cosine(
                sparse_code(self._fd['centroid'][l], obs_reps['centroid'][l]),
                sparse_code(self._fd['centroid'][l], goal_reps['centroid'][l]),
            )
            for l in range(L)
        ]
        entry["centroid_goal_code_cos"] = float(np.mean(fd4))
        entry["centroid_goal_code_cos_per_layer"] = fd4

        # FD5: per-layer activation goal code cosine
        fd5 = [
            code_cosine(
                sparse_code(self._fd['activation'][l], obs_reps['activation'][l]),
                sparse_code(self._fd['activation'][l], goal_reps['activation'][l]),
            )
            for l in range(L)
        ]
        entry["activation_goal_code_cos"] = float(np.mean(fd5))
        entry["activation_goal_code_cos_per_layer"] = fd5

        # FD6/FD7: SAE-coded goal code cosines (if SAE pipelines are present)
        if self._has_sae:
            sae_c_pipes = self._fd['sae_centroid']
            sae_a_pipes = self._fd['sae_activation']
            # Cache goal SAE codes
            if fp not in self._goal_sae_centroid_codes:
                self._goal_sae_centroid_codes[fp] = [
                    sae_encode_from_pipeline(sae_c_pipes[l], goal_reps['centroid'][l])
                    for l in range(L)
                ]
                self._goal_sae_activation_codes[fp] = [
                    sae_encode_from_pipeline(sae_a_pipes[l], goal_reps['activation'][l])
                    for l in range(L)
                ]
            goal_sae_c = self._goal_sae_centroid_codes[fp]
            goal_sae_a = self._goal_sae_activation_codes[fp]

            obs_sae_c_codes = [
                sae_encode_from_pipeline(sae_c_pipes[l], obs_reps['centroid'][l])
                for l in range(L)
            ]
            obs_sae_a_codes = [
                sae_encode_from_pipeline(sae_a_pipes[l], obs_reps['activation'][l])
                for l in range(L)
            ]
            fd6 = [sae_code_cosine(obs_sae_c_codes[l], goal_sae_c[l]) for l in range(L)]
            fd7 = [sae_code_cosine(obs_sae_a_codes[l], goal_sae_a[l]) for l in range(L)]
            entry["sae_centroid_goal_code_cos"] = float(np.mean(fd6))
            entry["sae_centroid_goal_code_cos_per_layer"] = fd6
            entry["sae_activation_goal_code_cos"] = float(np.mean(fd7))
            entry["sae_activation_goal_code_cos_per_layer"] = fd7

        # Stage assignment (if k-means models are available)
        if self._has_stages:
            entry["centroid_stage_per_layer"] = [
                stage_assign(self._fd['centroid'][l], obs_reps['centroid'][l])
                for l in range(L)
            ]
            entry["activation_stage_per_layer"] = [
                stage_assign(self._fd['activation'][l], obs_reps['activation'][l])
                for l in range(L)
            ]


# ---------------------------------------------------------------------------
# W2 ablation: random-projection variant of DictionaryDiagnosticJEPA
# ---------------------------------------------------------------------------

class RandomProjectionDictionaryDiagnosticJEPA(DictionaryDiagnosticJEPA):
    """
    Drop-in replacement for DictionaryDiagnosticJEPA that substitutes every
    LCH centroid (Jacobian row-sum) with a fixed random linear projection of
    the same MLP-block input.

    Used for the W2 ablation: if failure-prediction AUC is equivalent to the
    true centroid, the Jacobian structure is redundant and the signal is
    explained by the input embedding alone.  If centroid AUC >> RP AUC, the
    Jacobian captures structure beyond raw hidden states.

    Each layer l uses W_l  = row-normalised Gaussian (D×D) seeded at rp_seed+l
    for encoder layers and rp_seed+1000+l for predictor layers, ensuring encoder
    and predictor receive independent projections.
    """

    def __init__(self, jepa, feature_dicts, cem_n_steps, receding_steps_per_ep,
                 rp_seed: int = 42):
        super().__init__(jepa, feature_dicts, cem_n_steps, receding_steps_per_ep)
        self._rp_seed = rp_seed
        # CPU copies (source of truth for the matrices)
        self._rp_enc_cpu: "list[torch.Tensor] | None" = None
        self._rp_pred_cpu: "list[torch.Tensor] | None" = None
        # GPU copies (cached after first .to(device) to avoid repeated transfers)
        self._rp_enc_gpu: "list[torch.Tensor] | None" = None
        self._rp_pred_gpu: "list[torch.Tensor] | None" = None

    # ------------------------------------------------------------------
    # Lazy matrix builders — GPU copies cached after first use
    # ------------------------------------------------------------------

    def _enc_rp(self, D: int, L: int, device) -> "list[torch.Tensor]":
        if self._rp_enc_gpu is None:
            cpu = make_random_projections(D, L, self._rp_seed)
            self._rp_enc_cpu = cpu
            self._rp_enc_gpu = [m.to(device) for m in cpu]
        return self._rp_enc_gpu

    def _pred_rp(self, D: int, L: int, device) -> "list[torch.Tensor]":
        if self._rp_pred_gpu is None:
            cpu = make_random_projections(D, L, self._rp_seed + 1000)
            self._rp_pred_cpu = cpu
            self._rp_pred_gpu = [m.to(device) for m in cpu]
        return self._rp_pred_gpu

    # ------------------------------------------------------------------
    # Override centroid computation for predictor (E3, E5, parent log)
    # ------------------------------------------------------------------

    def _compute_centroids(self, window: torch.Tensor) -> torch.Tensor:
        N, HS, D = window.shape
        device = window.device
        L = len(self.predictor.transformer.layers)
        act_zero = torch.zeros(N, HS, self._action_dim, device=device)
        hook = PredictorMLPCentroidHook(self.predictor.transformer)
        rp = self._pred_rp(D, L, device)
        with torch.no_grad():
            act_emb = self.action_encoder(act_zero)
            self.predictor(window.detach(), act_emb)
            c = hook.token_centroids(token_idx=-1, rand_proj=rp)
        hook.remove()
        return c  # (N, L, D)

    # ------------------------------------------------------------------
    # Override centroid computation for encoder (E1, E5)
    # ------------------------------------------------------------------

    def _compute_encoder_centroids(self, pixels: torch.Tensor) -> torch.Tensor:
        vit_model = self.encoder
        vit_enc = vit_model.encoder
        L = len(vit_enc.layer)
        hook = ViTMLPCentroidHook(vit_enc)
        with torch.no_grad():
            vit_model(pixels, interpolate_pos_encoding=True)
            D = hook._mlp_inputs[0].shape[-1]
            rp = self._enc_rp(D, L, pixels.device)
            c = hook.cls_centroids(rand_proj=rp)
        hook.remove()
        return c  # (1, L, D)

    # ------------------------------------------------------------------
    # Override FD representation extractors (fd4 uses RP centroids)
    # ------------------------------------------------------------------

    def _obs_representations(self, info_dict: dict) -> "dict | None":
        obs_pixels = self._extract_pixels(info_dict, "pixels")
        if obs_pixels is None:
            return None
        device = next(self.parameters()).device
        obs_pixels = obs_pixels.to(device)

        vit_enc = self.encoder.encoder
        L = len(vit_enc.layer)
        hook = ViTMLPCentroidHook(vit_enc)
        with torch.no_grad():
            self.encoder(obs_pixels, interpolate_pos_encoding=True)
            D = hook._mlp_inputs[0].shape[-1]
            rp = self._enc_rp(D, L, device)
            c_tensor = hook.cls_centroids(rand_proj=rp)
        hook.remove()

        c_layers = c_tensor[0].detach().cpu().float().numpy()  # (L, D)
        if self._norm_c:
            norms = np.linalg.norm(c_layers, axis=-1, keepdims=True) + 1e-8
            c_layers = c_layers / norms

        a_layers = compute_activations_single(self.encoder, obs_pixels, normalize=self._norm_a)

        ctx_raw = info_dict["emb"]
        ctx_emb = ctx_raw[:, 0] if ctx_raw.ndim == 4 else ctx_raw
        embedding_vec = ctx_emb[0, -1, :].detach().cpu().float().numpy()

        return {'centroid': c_layers, 'activation': a_layers, 'embedding': embedding_vec}

    def _goal_representations(self, info_dict: dict, fp: str) -> "dict | None":
        if fp in self._goal_centroid_layers:
            return {
                'centroid': self._goal_centroid_layers[fp],
                'activation': self._goal_activation_layers[fp],
                'embedding': self._goal_embedding[fp],
            }

        goal_pixels = self._extract_pixels(info_dict, "goal")
        if goal_pixels is None:
            return None
        device = next(self.parameters()).device
        goal_pixels = goal_pixels.to(device)

        vit_enc = self.encoder.encoder
        L = len(vit_enc.layer)
        hook = ViTMLPCentroidHook(vit_enc)
        with torch.no_grad():
            self.encoder(goal_pixels, interpolate_pos_encoding=True)
            D = hook._mlp_inputs[0].shape[-1]
            rp = self._enc_rp(D, L, device)
            c_tensor = hook.cls_centroids(rand_proj=rp)
        hook.remove()

        c_layers = c_tensor[0].detach().cpu().float().numpy()
        if self._norm_c:
            norms = np.linalg.norm(c_layers, axis=-1, keepdims=True) + 1e-8
            c_layers = c_layers / norms

        a_layers = compute_activations_single(self.encoder, goal_pixels, normalize=self._norm_a)

        goal_emb_raw = info_dict["goal_emb"]
        e_vec = goal_emb_raw.reshape(goal_emb_raw.shape[0], -1, goal_emb_raw.shape[-1])
        e_vec = e_vec[0, -1, :].detach().cpu().float().numpy()

        self._goal_centroid_layers[fp] = c_layers
        self._goal_activation_layers[fp] = a_layers
        self._goal_embedding[fp] = e_vec

        return {'centroid': c_layers, 'activation': a_layers, 'embedding': e_vec}


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def _build_fd_arrays(log: list[dict], episode_successes: list[int]) -> dict:
    """Extend _build_ext_arrays with FD1–FD5 arrays (mean and per-layer)."""
    data = _build_ext_arrays(log, episode_successes)
    n_ep = data["n_ep"]
    max_steps = data["max_steps"]
    arrs = data["arrs"]

    # Determine number of layers from first log entry that has per-layer data
    n_layers = 0
    for e in log:
        pl = e.get("centroid_recon_err_per_layer", [])
        if pl:
            n_layers = len(pl)
            break

    scalar_keys = [
        "centroid_recon_err",
        "activation_recon_err",
        "embedding_recon_err",
        "centroid_goal_code_cos",
        "activation_goal_code_cos",
        "sae_centroid_goal_code_cos",
        "sae_activation_goal_code_cos",
    ]
    per_layer_keys = [
        ("centroid_recon_err_per_layer",              "centroid_recon_err_L{}"),
        ("activation_recon_err_per_layer",            "activation_recon_err_L{}"),
        ("centroid_goal_code_cos_per_layer",          "centroid_goal_code_cos_L{}"),
        ("activation_goal_code_cos_per_layer",        "activation_goal_code_cos_L{}"),
        ("sae_centroid_goal_code_cos_per_layer",      "sae_centroid_goal_code_cos_L{}"),
        ("sae_activation_goal_code_cos_per_layer",    "sae_activation_goal_code_cos_L{}"),
    ]

    for k in scalar_keys:
        arrs[k] = np.full((n_ep, max_steps), np.nan)
    for _, tmpl in per_layer_keys:
        for l in range(n_layers):
            arrs[tmpl.format(l)] = np.full((n_ep, max_steps), np.nan)

    seen: dict[str, int] = {}
    ep_steps: dict[int, list[dict]] = defaultdict(list)
    for e in log:
        fp = e["fingerprint"]
        if fp not in seen:
            seen[fp] = len(seen)
        ep_steps[seen[fp]].append(e)

    # Stage arrays (integer, -1 = no model)
    stage_layer_keys = [
        ("centroid_stage_per_layer",   "centroid_stage_L{}"),
        ("activation_stage_per_layer", "activation_stage_L{}"),
    ]
    for _, tmpl in stage_layer_keys:
        for l in range(n_layers):
            arrs[tmpl.format(l)] = np.full((n_ep, max_steps), -1, dtype=int)

    has_stages = False
    for ep_idx, steps in ep_steps.items():
        for t, e in enumerate(steps):
            for k in scalar_keys:
                v = e.get(k, float("nan"))
                arrs[k][ep_idx, t] = float(v) if not (isinstance(v, float) and np.isnan(v)) else np.nan
            for src_key, tmpl in per_layer_keys:
                vals = e.get(src_key, [])
                for l, v in enumerate(vals):
                    arrs[tmpl.format(l)][ep_idx, t] = float(v)
            for src_key, tmpl in stage_layer_keys:
                vals = e.get(src_key, [])
                if vals:
                    has_stages = True
                for l, v in enumerate(vals):
                    arrs[tmpl.format(l)][ep_idx, t] = int(v)

    data["n_layers"] = n_layers
    data["has_stages"] = has_stages
    return data


def _analyse_fd(log: list[dict], episode_successes: list[int]) -> str:
    """Analysis section for FD1–FD5 with per-layer AUC tables."""
    lines: list[str] = []

    def emit(s: str = "") -> None:
        print(s)
        lines.append(s)

    def _auc_scalar(mean_v, suc_v, invert=False):
        fail_lbl = (suc_v == 0).astype(int)
        vals = (-mean_v if invert else mean_v)
        valid_v = ~np.isnan(vals)
        if valid_v.sum() < 2 or len(np.unique(fail_lbl[valid_v])) < 2:
            return float("nan")
        return float(roc_auc_score(fail_lbl[valid_v], vals[valid_v]))

    data = _build_fd_arrays(log, episode_successes)
    arrs = data["arrs"]
    suc = data["success"]
    max_s = data["max_steps"]
    n_layers = data.get("n_layers", 0)
    valid = ~np.isnan(suc)
    suc_v = suc[valid]
    n_suc = int((suc == 1).sum())
    n_fail = int((suc == 0).sum())

    emit("\n" + "=" * 70)
    emit("FEATURE DICTIONARY ANALYSIS (FD1–FD5)")
    emit("=" * 70)
    emit(f"Episodes: {data['n_ep']}  success={n_suc}  fail={n_fail}  enc_layers={n_layers}")

    # Baselines
    emit("\n--- Baseline reference ---")
    for label, key, invert in [
        ("emb_cost (1-cos → flip)",    "emb_cost_best", False),
        ("pred_L0_cos (↑ = success)",  "pred_L0_cos",   True),
        ("calib_L0_cos (↑ = success)", "calib_L0_cos",  True),
    ]:
        arr = arrs.get(key)
        if arr is None or np.all(np.isnan(arr)):
            continue
        mean_v = np.nanmean(arr, axis=1)[valid]
        auc = _auc_scalar(mean_v, suc_v, invert=invert)
        rho, p = _spearman(mean_v, suc_v)
        emit(f"  {label:<35}  AUC={auc:.4f}  ρ={rho:+.4f}  p={p:.4f}")

    # ------------------------------------------------------------------
    # FD1/FD2: Reconstruction errors — mean + per-layer
    # ------------------------------------------------------------------
    emit("\n--- FD1–FD3: Reconstruction errors (high = OOD relative to training) ---")
    for label, key in [
        ("centroid_recon_err (FD1)",   "centroid_recon_err"),
        ("activation_recon_err (FD2)", "activation_recon_err"),
        ("embedding_recon_err (FD3)",  "embedding_recon_err"),
    ]:
        arr = arrs.get(key)
        if arr is None or np.all(np.isnan(arr)):
            continue
        mean_v = np.nanmean(arr, axis=1)[valid]
        auc = _auc_scalar(mean_v, suc_v)
        rho, p = _spearman(mean_v, suc_v)
        ms = float(np.nanmean(arr[suc == 1]))
        mf = float(np.nanmean(arr[suc == 0]))
        emit(f"  {label:<30}  AUC={auc:.4f}  ρ={rho:+.4f}  p={p:.4f}  "
             f"Mean(S)={ms:.4f}  Mean(F)={mf:.4f}")

    # Per-layer tables for FD1 and FD2
    for label, tmpl in [("centroid", "centroid_recon_err_L{}"),
                         ("activation", "activation_recon_err_L{}")]:
        if n_layers == 0:
            break
        emit(f"\n  Per-layer {label} recon err AUC (high recon → fail):")
        emit(f"  {'Layer':>6}  {'AUC':>6}  {'ρ':>8}  {'p':>8}  "
             f"{'Mean(S)':>9}  {'Mean(F)':>9}")
        for l in range(n_layers):
            arr = arrs.get(tmpl.format(l))
            if arr is None or np.all(np.isnan(arr)):
                continue
            mean_v = np.nanmean(arr, axis=1)[valid]
            auc = _auc_scalar(mean_v, suc_v)
            rho, p = _spearman(mean_v, suc_v)
            ms = float(np.nanmean(arr[suc == 1]))
            mf = float(np.nanmean(arr[suc == 0]))
            emit(f"  L{l:>5}  {auc:>6.4f}  {rho:>8.4f}  {p:>8.4f}  "
                 f"{ms:>9.4f}  {mf:>9.4f}")

    # Per-step for mean reconstruction metrics
    for key, lbl in [("centroid_recon_err", "centroid_recon_err"),
                     ("activation_recon_err", "activation_recon_err"),
                     ("embedding_recon_err", "embedding_recon_err")]:
        arr = arrs.get(key)
        if arr is None or np.all(np.isnan(arr)):
            continue
        emit(f"\n  Per-step {lbl}  success vs fail:")
        emit(f"  {'Step':>4}  {'Mean(S)':>10}  {'Mean(F)':>10}  {'t':>8}  {'p':>8}")
        for t in range(max_s):
            r = _step_stats(arr, suc, t)
            emit(f"  {t:>4}  {r['mean_success']:>10.5f}  {r['mean_fail']:>10.5f}"
                 f"  {r['t']:>8.3f}  {r['p']:>8.4f}")

    # ------------------------------------------------------------------
    # FD4/FD5: Goal code cosine — mean + per-layer
    # ------------------------------------------------------------------
    emit("\n--- FD4–FD7: Goal code cosine (high = obs aligns with goal) ---")
    for label, key in [
        ("centroid_goal_code_cos (FD4)",        "centroid_goal_code_cos"),
        ("activation_goal_code_cos (FD5)",      "activation_goal_code_cos"),
        ("sae_centroid_goal_code_cos (FD6)",    "sae_centroid_goal_code_cos"),
        ("sae_activation_goal_code_cos (FD7)",  "sae_activation_goal_code_cos"),
    ]:
        arr = arrs.get(key)
        if arr is None or np.all(np.isnan(arr)):
            continue
        mean_v = np.nanmean(arr, axis=1)[valid]
        auc = _auc_scalar(mean_v, suc_v, invert=True)
        rho, p = _spearman(mean_v, suc_v)
        ms = float(np.nanmean(arr[suc == 1]))
        mf = float(np.nanmean(arr[suc == 0]))
        emit(f"  {label:<33}  AUC={auc:.4f}  ρ={rho:+.4f}  p={p:.4f}  "
             f"Mean(S)={ms:.4f}  Mean(F)={mf:.4f}")

    for label, tmpl in [("centroid (fd4)", "centroid_goal_code_cos_L{}"),
                         ("activation (fd5)", "activation_goal_code_cos_L{}"),
                         ("SAE centroid (fd6)", "sae_centroid_goal_code_cos_L{}"),
                         ("SAE activation (fd7)", "sae_activation_goal_code_cos_L{}")]:
        if n_layers == 0:
            break
        emit(f"\n  Per-layer {label} goal code cosine AUC (↑ = success):")
        emit(f"  {'Layer':>6}  {'AUC':>6}  {'ρ':>8}  {'p':>8}  "
             f"{'Mean(S)':>9}  {'Mean(F)':>9}")
        for l in range(n_layers):
            arr = arrs.get(tmpl.format(l))
            if arr is None or np.all(np.isnan(arr)):
                continue
            mean_v = np.nanmean(arr, axis=1)[valid]
            auc = _auc_scalar(mean_v, suc_v, invert=True)
            rho, p = _spearman(mean_v, suc_v)
            ms = float(np.nanmean(arr[suc == 1]))
            mf = float(np.nanmean(arr[suc == 0]))
            emit(f"  L{l:>5}  {auc:>6.4f}  {rho:>8.4f}  {p:>8.4f}  "
                 f"{ms:>9.4f}  {mf:>9.4f}")

    for key, lbl in [("centroid_goal_code_cos", "centroid_goal_code_cos"),
                     ("activation_goal_code_cos", "activation_goal_code_cos")]:
        arr = arrs.get(key)
        if arr is None or np.all(np.isnan(arr)):
            continue
        emit(f"\n  Per-step {lbl}  success vs fail:")
        emit(f"  {'Step':>4}  {'Mean(S)':>10}  {'Mean(F)':>10}  {'t':>8}  {'p':>8}")
        for t in range(max_s):
            r = _step_stats(arr, suc, t)
            emit(f"  {t:>4}  {r['mean_success']:>10.4f}  {r['mean_fail']:>10.4f}"
                 f"  {r['t']:>8.3f}  {r['p']:>8.4f}")

    # ------------------------------------------------------------------
    # Centroid vs activation: direct comparison (mean AUC and best-layer)
    # ------------------------------------------------------------------
    emit("\n--- Centroid vs. activation dictionary: direct comparison ---")
    emit("  Tests LCH hypothesis: centroid dictionaries outperform activation dictionaries.")
    for metric_c, metric_a, tmpl_c, tmpl_a, name, recon in [
        ("centroid_recon_err", "activation_recon_err",
         "centroid_recon_err_L{}", "activation_recon_err_L{}",
         "reconstruction error (FD1 vs FD2)", True),
        ("centroid_goal_code_cos", "activation_goal_code_cos",
         "centroid_goal_code_cos_L{}", "activation_goal_code_cos_L{}",
         "goal code cosine (FD4 vs FD5)", False),
    ]:
        arr_c = arrs.get(metric_c)
        arr_a = arrs.get(metric_a)
        if arr_c is None or arr_a is None:
            continue
        auc_c = _auc_scalar(np.nanmean(arr_c, axis=1)[valid], suc_v, invert=not recon)
        auc_a = _auc_scalar(np.nanmean(arr_a, axis=1)[valid], suc_v, invert=not recon)
        winner = "centroid" if auc_c > auc_a else "activation"
        emit(f"  {name}:")
        emit(f"    mean  centroid  AUC={auc_c:.4f}")
        emit(f"    mean  activation AUC={auc_a:.4f}")
        emit(f"    Winner (mean): {winner}  Δ={abs(auc_c-auc_a):.4f}")
        # best layer
        if n_layers > 0:
            best_c = max(
                (_auc_scalar(np.nanmean(arrs[tmpl_c.format(l)], axis=1)[valid],
                             suc_v, invert=not recon), l)
                for l in range(n_layers) if tmpl_c.format(l) in arrs
            )
            best_a = max(
                (_auc_scalar(np.nanmean(arrs[tmpl_a.format(l)], axis=1)[valid],
                             suc_v, invert=not recon), l)
                for l in range(n_layers) if tmpl_a.format(l) in arrs
            )
            winner_best = "centroid" if best_c[0] > best_a[0] else "activation"
            emit(f"    best  centroid  AUC={best_c[0]:.4f}  (L{best_c[1]})")
            emit(f"    best  activation AUC={best_a[0]:.4f}  (L{best_a[1]})")
            emit(f"    Winner (best layer): {winner_best}  Δ={abs(best_c[0]-best_a[0]):.4f}")

    emit("\n" + "=" * 70)
    return "\n".join(lines)


def _analyse_stages(data: dict) -> str:
    """
    Stage-trajectory analysis.  Requires k-means models in the pipelines.

    For each ViT layer and each representation (centroid, activation):
      - Per-stage success rate
      - Stage entropy per episode (success vs fail)
      - Unique stages visited per episode (success vs fail)
      - Most common first-to-last stage transition patterns
    """
    lines: list[str] = []

    def emit(s: str = "") -> None:
        print(s)
        lines.append(s)

    arrs = data["arrs"]
    suc = data["success"]
    n_layers = data.get("n_layers", 0)
    max_steps = data["max_steps"]
    n_suc = int((suc == 1).sum())
    n_fail = int((suc == 0).sum())

    emit("\n" + "=" * 70)
    emit("STAGE TRAJECTORY ANALYSIS")
    emit("=" * 70)
    emit(f"Episodes: {data['n_ep']}  success={n_suc}  fail={n_fail}")

    def _stage_metrics(stage_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Per-episode: entropy, unique-stage count, final stage.
        stage_arr: (n_ep, max_steps), -1 = unobserved.
        Returns: (entropy, n_unique, final_stage) each shape (n_ep,).
        """
        entropies = np.zeros(stage_arr.shape[0])
        n_unique = np.zeros(stage_arr.shape[0], dtype=int)
        final_stage = np.full(stage_arr.shape[0], -1, dtype=int)
        for i, row in enumerate(stage_arr):
            valid = row[row >= 0]
            if len(valid) == 0:
                entropies[i] = np.nan
                continue
            counts = np.bincount(valid)
            probs = counts / counts.sum()
            probs = probs[probs > 0]
            entropies[i] = float(-np.sum(probs * np.log(probs + 1e-12)))
            n_unique[i] = int((counts > 0).sum())
            # last valid stage
            for t in range(max_steps - 1, -1, -1):
                if stage_arr[i, t] >= 0:
                    final_stage[i] = stage_arr[i, t]
                    break
        return entropies, n_unique, final_stage

    def _transition_seq(stage_arr: np.ndarray, ep_idx: int) -> list[int]:
        """Compressed stage sequence (remove consecutive duplicates)."""
        row = stage_arr[ep_idx]
        seq = []
        prev = -1
        for s in row:
            if s >= 0 and s != prev:
                seq.append(int(s))
                prev = s
        return seq

    def _mean_std(arr, mask):
        v = arr[mask]
        v = v[~np.isnan(v)]
        if len(v) == 0:
            return float("nan"), float("nan")
        return float(np.mean(v)), float(np.std(v))

    for rep_name, tmpl in [("centroid", "centroid_stage_L{}"),
                            ("activation", "activation_stage_L{}")]:
        emit(f"\n--- {rep_name} stage analysis ---")

        # Find the layer with the most stage variation (highest mean entropy)
        best_layer, best_entropy = 0, -1.0
        for l in range(n_layers):
            arr = arrs.get(tmpl.format(l))
            if arr is None:
                continue
            ents, _, _ = _stage_metrics(arr)
            me = float(np.nanmean(ents))
            if me > best_entropy:
                best_entropy, best_layer = me, l

        emit(f"  Most variable layer: L{best_layer} (mean entropy={best_entropy:.3f})")

        # Detailed analysis for the best layer
        arr = arrs.get(tmpl.format(best_layer))
        if arr is None:
            continue

        ents, n_unique, final_stage = _stage_metrics(arr)
        suc_mask = suc == 1
        fail_mask = suc == 0

        ms_ent, ss_ent = _mean_std(ents, suc_mask)
        mf_ent, sf_ent = _mean_std(ents, fail_mask)
        ms_uniq, ss_uniq = _mean_std(n_unique.astype(float), suc_mask)
        mf_uniq, sf_uniq = _mean_std(n_unique.astype(float), fail_mask)

        emit(f"  L{best_layer} entropy:      success={ms_ent:.3f}±{ss_ent:.3f}  "
             f"fail={mf_ent:.3f}±{sf_ent:.3f}")
        emit(f"  L{best_layer} unique stages: success={ms_uniq:.2f}±{ss_uniq:.2f}  "
             f"fail={mf_uniq:.2f}±{sf_uniq:.2f}")

        # Per-stage success rate
        n_stages = int(arr[arr >= 0].max()) + 1 if (arr >= 0).any() else 0
        if n_stages > 0:
            emit(f"\n  Per-stage success rate (L{best_layer}):")
            emit(f"  {'Stage':>6}  {'S_eps':>6}  {'F_eps':>6}  {'SR%':>6}")
            # use final stage assignment
            for s in range(n_stages):
                n_s = int(((final_stage == s) & suc_mask).sum())
                n_f = int(((final_stage == s) & fail_mask).sum())
                sr = 100 * n_s / (n_s + n_f) if (n_s + n_f) > 0 else float("nan")
                emit(f"  {s:>6}  {n_s:>6}  {n_f:>6}  {sr:>6.1f}")

        # Most common stage sequences (success vs fail, L_best)
        seq_count: dict[tuple, list[int]] = {}  # seq → [n_suc, n_fail]
        for i in range(data["n_ep"]):
            seq = tuple(_transition_seq(arr, i))
            if seq not in seq_count:
                seq_count[seq] = [0, 0]
            if suc[i] == 1:
                seq_count[seq][0] += 1
            else:
                seq_count[seq][1] += 1

        emit(f"\n  Most common stage sequences (L{best_layer}, top 8):")
        emit(f"  {'Sequence':<25}  {'Succ':>5}  {'Fail':>5}")
        for seq, (ns, nf) in sorted(seq_count.items(), key=lambda x: -(x[1][0] + x[1][1]))[:8]:
            emit(f"  {str(list(seq)):<25}  {ns:>5}  {nf:>5}")

        # Per-layer entropy summary (success vs fail)
        emit(f"\n  Per-layer stage entropy (success vs fail mean):")
        emit(f"  {'Layer':>6}  {'Succ':>8}  {'Fail':>8}  {'Δ':>8}")
        for l in range(n_layers):
            arr_l = arrs.get(tmpl.format(l))
            if arr_l is None:
                continue
            ents_l, _, _ = _stage_metrics(arr_l)
            ms, _ = _mean_std(ents_l, suc_mask)
            mf, _ = _mean_std(ents_l, fail_mask)
            delta = ms - mf if not (np.isnan(ms) or np.isnan(mf)) else float("nan")
            emit(f"  L{l:>5}  {ms:>8.3f}  {mf:>8.3f}  {delta:>+8.3f}")

    emit("\n" + "=" * 70)
    return "\n".join(lines)


def _analyse_combination(data: dict) -> str:
    """
    Two new analyses using the already-built per-episode arrays:

    GAP-1  Logistic combination of calib_L0_cos + centroid_goal_code_cos_L9.
           Tests whether the best in-distribution signal (calib) and the best
           OOD-robust signal (centroid_goal_code_cos_L9) are complementary.

    GAP-2  Multi-layer logistic probe on all 12 per-layer centroid_goal_code_cos
           values.  Tests whether combining layers beats the best single layer
           (L9, AUC=0.847).
    """
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import StratifiedKFold

    lines: list[str] = []

    def emit(s: str = "") -> None:
        print(s)
        lines.append(s)

    arrs = data["arrs"]
    suc = data["success"]
    valid = ~np.isnan(suc)
    suc_v = suc[valid].astype(int)
    n_suc = int((suc_v == 1).sum())
    n_fail = int((suc_v == 0).sum())
    n_layers = data.get("n_layers", 0)

    def _auc_scalar(vals, labels, invert=False):
        v = -vals if invert else vals
        mask = ~np.isnan(v)
        if mask.sum() < 4 or len(np.unique(labels[mask])) < 2:
            return float("nan")
        fail_lbl = (labels[mask] == 0).astype(int)
        return float(roc_auc_score(fail_lbl, v[mask]))

    emit("\n" + "=" * 70)
    emit("GAP ANALYSES — COMBINATION AND MULTI-LAYER PROBE")
    emit("=" * 70)
    emit(f"Episodes: success={n_suc}  fail={n_fail}")

    # ------------------------------------------------------------------
    # GAP-1: calib_L0_cos + centroid_goal_code_cos_L9
    # ------------------------------------------------------------------
    emit("\n--- GAP-1: calib_L0_cos + centroid_goal_code_cos_L9 combination ---")
    calib_arr = arrs.get("calib_L0_cos")
    fd4_L9_arr = arrs.get("centroid_goal_code_cos_L9")

    if calib_arr is None or fd4_L9_arr is None:
        emit("  Missing calib_L0_cos or centroid_goal_code_cos_L9 — skipping.")
    else:
        calib_mean = np.nanmean(calib_arr, axis=1)[valid]
        fd4_mean = np.nanmean(fd4_L9_arr, axis=1)[valid]

        auc_calib = _auc_scalar(calib_mean, suc_v, invert=True)
        auc_fd4 = _auc_scalar(fd4_mean, suc_v, invert=True)

        emit(f"  calib_L0_cos alone           AUC={auc_calib:.4f}")
        emit(f"  centroid_goal_code_cos_L9    AUC={auc_fd4:.4f}")

        # Logistic regression combination (cross-validated)
        both_valid = ~np.isnan(calib_mean) & ~np.isnan(fd4_mean)
        if both_valid.sum() >= 10 and len(np.unique(suc_v[both_valid])) == 2:
            X = np.column_stack([calib_mean[both_valid], fd4_mean[both_valid]])
            y = (suc_v[both_valid] == 1).astype(int)
            scaler = StandardScaler()
            X_s = scaler.fit_transform(X)
            n_splits = min(5, min(int(y.sum()), int((1 - y).sum())))
            if n_splits >= 2:
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                lr = LogisticRegressionCV(cv=cv, scoring="roc_auc", max_iter=500,
                                          random_state=42, n_jobs=1)
                lr.fit(X_s, y)
                from sklearn.model_selection import cross_val_score
                aucs = cross_val_score(lr, X_s, y, cv=cv, scoring="roc_auc")
                emit(f"  Logistic(calib + fd4_L9) CV AUC={aucs.mean():.4f} ± {aucs.std():.4f}")
                emit(f"    Coefficients: calib={lr.coef_[0][0]:+.3f}  fd4_L9={lr.coef_[0][1]:+.3f}")
            else:
                emit(f"  Too few samples per class for CV (n_suc={y.sum()}, n_fail={(1-y).sum()})")

        # Pearson correlation between the two signals
        both_v = ~np.isnan(calib_mean) & ~np.isnan(fd4_mean)
        if both_v.sum() >= 3:
            from scipy import stats as _stats
            r, p = _stats.pearsonr(calib_mean[both_v], fd4_mean[both_v])
            emit(f"  Pearson r(calib, fd4_L9) = {r:.4f}  p={p:.4f}")
            emit(f"  {'Independent signal' if abs(r) < 0.3 else 'Correlated signals'}"
                 f" (|r|={abs(r):.3f})")

    # ------------------------------------------------------------------
    # GAP-2: Multi-layer logistic probe for centroid goal code cosine
    # ------------------------------------------------------------------
    emit("\n--- GAP-2: Multi-layer logistic probe on centroid_goal_code_cos ---")
    layer_arrs = [arrs.get(f"centroid_goal_code_cos_L{l}") for l in range(n_layers)]
    valid_layers = [l for l, a in enumerate(layer_arrs) if a is not None and not np.all(np.isnan(a))]

    if len(valid_layers) < 2:
        emit("  Insufficient per-layer data.")
    else:
        # Individual layer AUCs
        single_aucs = {}
        for l in valid_layers:
            arr = layer_arrs[l]
            mv = np.nanmean(arr, axis=1)[valid]
            single_aucs[l] = _auc_scalar(mv, suc_v, invert=True)
        best_l = max(single_aucs, key=lambda k: single_aucs[k] if not np.isnan(single_aucs[k]) else -1)
        emit(f"  Best single layer: L{best_l} (AUC={single_aucs[best_l]:.4f})")

        # Multi-layer feature matrix
        feature_cols = []
        for l in valid_layers:
            arr = layer_arrs[l]
            mv = np.nanmean(arr, axis=1)[valid]
            feature_cols.append(mv)
        X_all = np.column_stack(feature_cols)
        row_valid = ~np.any(np.isnan(X_all), axis=1)
        y_all = (suc_v == 1).astype(int)

        if row_valid.sum() >= 10 and len(np.unique(y_all[row_valid])) == 2:
            X_f = X_all[row_valid]
            y_f = y_all[row_valid]
            scaler = StandardScaler()
            X_fs = scaler.fit_transform(X_f)
            n_splits = min(5, min(int(y_f.sum()), int((1 - y_f).sum())))
            if n_splits >= 2:
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                lr = LogisticRegressionCV(cv=cv, scoring="roc_auc", max_iter=500,
                                          random_state=42, n_jobs=1)
                from sklearn.model_selection import cross_val_score
                aucs = cross_val_score(lr, X_fs, y_f, cv=cv, scoring="roc_auc")
                lr.fit(X_fs, y_f)
                emit(f"  All-layer probe CV AUC={aucs.mean():.4f} ± {aucs.std():.4f}  "
                     f"(n_layers={len(valid_layers)})")
                emit(f"  vs best single layer L{best_l} AUC={single_aucs[best_l]:.4f}  "
                     f"Δ={aucs.mean()-single_aucs[best_l]:+.4f}")
                # Top contributing layers
                coefs = np.abs(lr.coef_[0])
                ranked = sorted(zip(valid_layers, coefs), key=lambda x: -x[1])
                top3 = ranked[:3]
                emit(f"  Top 3 layers by |coef|: " +
                     "  ".join(f"L{l}={c:.3f}" for l, c in top3))
            else:
                emit(f"  Too few samples per class for CV.")
        else:
            emit(f"  Insufficient valid rows ({row_valid.sum()}) for logistic probe.")

    # ------------------------------------------------------------------
    # GAP-3: Adaptive replanning analysis (requires >= 3 receding steps)
    # ------------------------------------------------------------------
    emit("\n--- GAP-3: Adaptive replanning — extra steps vs calib quality ---")
    max_steps = data["max_steps"]
    if max_steps < 3:
        emit(f"  Only {max_steps} receding step(s) — need >= 3 for this analysis.")
        emit("  Re-run with eval_budget=100 (horizon=5, action_block=5) to get 4 steps.")
    else:
        calib_arr = arrs.get("calib_L0_cos")
        if calib_arr is None:
            emit("  calib_L0_cos not available.")
        else:
            # Step 1 calib values (step 0 is always NaN)
            calib_s1 = calib_arr[:, 1]
            has_s1 = ~np.isnan(calib_s1) & ~np.isnan(suc)
            if has_s1.sum() < 4:
                emit(f"  Not enough episodes with step-1 calib ({has_s1.sum()}).")
            else:
                s1_vals = calib_s1[has_s1]
                s1_suc = suc[has_s1]
                thresh = float(np.nanpercentile(s1_vals, 25))  # bottom quartile = "low calib"
                low_calib = s1_vals < thresh
                high_calib = ~low_calib

                sr_all = float((s1_suc == 1).mean())
                sr_low = float((s1_suc[low_calib] == 1).mean()) if low_calib.sum() > 0 else float("nan")
                sr_high = float((s1_suc[high_calib] == 1).mean()) if high_calib.sum() > 0 else float("nan")

                emit(f"  calib_L0_cos threshold (25th pctile): {thresh:.5f}")
                emit(f"  SR overall:         {sr_all:.3f}  (n={has_s1.sum()})")
                emit(f"  SR high-calib (>=): {sr_high:.3f}  (n={high_calib.sum()})")
                emit(f"  SR low-calib  (<):  {sr_low:.3f}  (n={low_calib.sum()})")
                emit(f"  SR gap (high-low):  {sr_high-sr_low:+.3f}")

                # Show per-step success rate if we can infer it from step signal
                # We can use emb_cost trajectory as a proxy
                emb_arr = arrs.get("emb_cost_best")
                if emb_arr is not None:
                    emit(f"\n  emb_cost trajectory for low-calib vs high-calib episodes:")
                    emit(f"  {'Step':>4}  {'Mean(hi-cal)':>13}  {'Mean(lo-cal)':>13}  {'Δ':>8}")
                    for t in range(max_steps):
                        vals_t = emb_arr[:, t][has_s1]
                        m_hi = float(np.nanmean(vals_t[high_calib]))
                        m_lo = float(np.nanmean(vals_t[low_calib]))
                        emit(f"  {t:>4}  {m_hi:>13.5f}  {m_lo:>13.5f}  {m_lo-m_hi:>+8.5f}")

    emit("\n" + "=" * 70)
    return "\n".join(lines)


def analyse_with_fd(log: list[dict], episode_successes: list[int]) -> str:
    """Full analysis: E1–E5 + FD1–FD5 + combination probes + stage trajectories."""
    e1e5 = analyse_extended(log, episode_successes)
    data = _build_fd_arrays(log, episode_successes)
    fd = _analyse_fd(log, episode_successes)
    combo = _analyse_combination(data)
    stage = _analyse_stages(data) if data.get("has_stages") else ""
    return e1e5 + "\n" + fd + "\n" + combo + ("\n" + stage if stage else "")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="./config/eval", config_name="pusht")
def run(cfg: DictConfig):
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget
    ), "horizon × action_block must be <= eval_budget"

    stablewm_home = os.environ.get("STABLEWM_HOME", "")
    results_path = (
        Path(stablewm_home) if stablewm_home else Path(swm.data.utils.get_cache_dir())
    )

    # Random-projection ablation mode (W2): rp_seed > 0 activates RP variant
    rp_seed: int = int(cfg.get("rp_seed", 0))
    # SAE strategy variant: use_sae_dict=true loads feature_dicts_sae.pt
    use_sae_dict: bool = bool(cfg.get("use_sae_dict", False))

    # Load feature dictionaries (RP variant uses *_rp.pt, SAE variant uses *_sae.pt)
    default_dict_path = _DEFAULT_DICT_PATH.format(dataset_name=cfg.eval.dataset_name)
    if use_sae_dict:
        dict_path = results_path / default_dict_path.replace(".pt", "_sae.pt")
    elif rp_seed > 0:
        dict_path = results_path / default_dict_path.replace(".pt", "_rp.pt")
    else:
        dict_path = results_path / default_dict_path
    if not dict_path.exists():
        raise FileNotFoundError(
            f"Feature dictionary not found at {dict_path}. "
            f"Run build_feature_dictionary.py{'  --use-random-projection' if rp_seed else ''} first."
        )
    print(f"Loading feature dictionaries from {dict_path}")
    feature_dicts = torch.load(dict_path, map_location="cpu", weights_only=False)
    meta = feature_dicts.get("meta", {})
    print(f"  Built from {meta.get('n_collected', '?')} training observations, "
          f"{meta.get('n_atoms', '?')} atoms")
    # Single-sample inference: n_jobs=-1 spawns loky workers per call, exhausting
    # semaphore and folder limits over hundreds of calls.  Force single-threaded.
    for _k in ("centroid", "activation", "embedding"):
        if _k in feature_dicts and "dict_learner" in feature_dicts[_k]:
            feature_dicts[_k]["dict_learner"].n_jobs = 1
    # Per-layer centroid/activation pipelines
    for _rep in ("centroid", "activation"):
        for _pipe in feature_dicts.get(_rep, []):
            if "dict_learner" in _pipe:
                _pipe["dict_learner"].n_jobs = 1

    cem_n_steps: int = 30
    receding_steps_per_ep: int = max(
        1,
        cfg.eval.eval_budget // (cfg.plan_config.horizon * cfg.plan_config.action_block),
    )

    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))

    transform = {"pixels": img_transform(cfg), "goal": img_transform(cfg)}

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(dataset.get_col_data(col_name), return_index=True)

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col == "pixels":
            continue
        processor = preprocessing.StandardScaler()
        col_data = dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor
        if col != "action":
            process[f"goal_{col}"] = process[col]

    policy_name = cfg.get("policy", "random")
    if policy_name == "random":
        model = None
        policy = swm.policy.RandomPolicy()
    else:
        ckpt_path = _resolve_ckpt_local(policy_name)
        print(f"Loading model from {ckpt_path}")
        jepa = load_model(str(ckpt_path), device="cuda")
        _model_cls = RandomProjectionDictionaryDiagnosticJEPA if rp_seed > 0 else DictionaryDiagnosticJEPA
        _extra_kwargs = {"rp_seed": rp_seed} if rp_seed > 0 else {}
        if rp_seed > 0:
            print(f"Random-projection ablation mode: rp_seed={rp_seed}")
        model = _model_cls(
            jepa,
            feature_dicts=feature_dicts,
            cem_n_steps=cem_n_steps,
            receding_steps_per_ep=receding_steps_per_ep,
            **_extra_kwargs,
        )
        model = model.to("cuda").eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        print(f"cem_n_steps={cem_n_steps}  receding_steps_per_ep={receding_steps_per_ep}")

        config = swm.PlanConfig(**cfg.plan_config)
        solver = hydra.utils.instantiate(cfg.solver, model=model)
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=config, process=process, transform=transform
        )

    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    max_start_per_row = np.array(
        [max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)]
    )
    valid_mask = dataset.get_col_data("step_idx") <= max_start_per_row
    valid_indices = np.nonzero(valid_mask)[0]
    print(valid_mask.sum(), "valid starting points found.")

    g = np.random.default_rng(cfg.seed)
    random_episode_indices = np.sort(
        valid_indices[
            g.choice(len(valid_indices) - 1, size=cfg.eval.num_eval, replace=False)
        ]
    )
    eval_episodes = dataset.get_row_data(random_episode_indices)[col_name]
    eval_start_idx = dataset.get_row_data(random_episode_indices)["step_idx"]

    world.set_policy(policy)

    start_time = time.time()
    metrics = world.evaluate_from_dataset(
        dataset,
        start_steps=eval_start_idx.tolist(),
        goal_offset_steps=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget,
        episodes_idx=eval_episodes.tolist(),
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        video_path=results_path,
    )
    elapsed = time.time() - start_time

    episode_successes: list[int] = metrics.get("episode_successes", [])
    metrics_display = {k: v for k, v in metrics.items() if k != "seeds"}
    print(metrics_display)

    analysis_text = ""
    if model is not None and model._log:
        analysis_text = analyse_with_fd(model._log, episode_successes)
    elif model is not None:
        print("WARNING: model._log is empty.")

    out_path = results_path / cfg.output.filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a") as f:
        f.write("\n==== CONFIG ====\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write(f"cem_n_steps: {cem_n_steps}\n")
        f.write(f"receding_steps_per_ep: {receding_steps_per_ep}\n")
        f.write("\n==== RESULTS ====\n")
        f.write(f"metrics: {metrics_display}\n")
        f.write(f"evaluation_time: {elapsed:.1f}s\n")
        if analysis_text:
            f.write("\n==== FEATURE DICTIONARY ANALYSIS ====\n")
            f.write(analysis_text)
            f.write("\n")
    print(f"Results written to {out_path}")

    # Save raw log + episode successes to JSON for downstream combination analysis
    if model is not None and model._log:
        import json
        import numpy as _np

        class _NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, _np.ndarray):
                    return obj.tolist()
                if isinstance(obj, _np.integer):
                    return int(obj)
                if isinstance(obj, _np.floating):
                    return float(obj)
                if isinstance(obj, _np.bool_):
                    return bool(obj)
                return super().default(obj)

        log_path = out_path.with_suffix(".log.json")
        payload = {
            "episode_successes": episode_successes,
            "receding_steps_per_ep": receding_steps_per_ep,
            "seed": cfg.seed,
            "goal_offset_steps": cfg.eval.goal_offset_steps,
            "eval_budget": cfg.eval.eval_budget,
            "horizon": cfg.plan_config.horizon,
            "log": model._log,
        }
        with log_path.open("w") as jf:
            json.dump(payload, jf, cls=_NumpyEncoder)
        print(f"Raw log saved to {log_path}")


if __name__ == "__main__":
    run()
