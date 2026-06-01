"""
Diagnostic evaluation: wraps the JEPA model in DiagnosticJEPA to log centroid
statistics for the best-cost planned trajectory at each receding-horizon step.
After evaluation the log entries are correlated with per-episode success labels.

Usage:
    python eval_planning_diagnostic.py --config-name=pusht policy=pusht/lewm solver=cem \
      "plan_config.horizon=10" "plan_config.receding_horizon=10" \
      "eval.num_eval=100" "output.filename=pusht/planning_diag.txt"

Hardcoded defaults (matching config):
    CEM n_steps   = 30
    eval_budget   = 50
    action_block  = 5  -> receding_steps_per_ep = eval_budget / (horizon * action_block)
                                                 = 50 / (10 * 5) = 10
"""

import os

os.environ["MUJOCO_GL"] = "osmesa"
os.environ.setdefault("STABLEWM_HOME", str(Path.home() / ".stable-wm"))

import time
from collections import defaultdict
from pathlib import Path

import hydra
import numpy as np
import stable_pretraining as spt
import torch
import torch.nn.functional as F
from einops import rearrange
from omegaconf import DictConfig, OmegaConf
from scipy import stats
from sklearn import preprocessing
from sklearn.metrics import roc_auc_score
from torch import nn
from torchvision.transforms import v2 as transforms
import stable_worldmodel as swm

from centroids import load_model, PredictorMLPCentroidHook
from jepa import JEPA

_HISTORY_SIZE = 3  # must match model training config (wm.history_size)


# ---------------------------------------------------------------------------
# DiagnosticJEPA
# ---------------------------------------------------------------------------

class DiagnosticJEPA(JEPA):
    """
    Thin wrapper around a JEPA model that logs centroid statistics for the
    best-cost sample's trajectory endpoint at each receding-horizon step.

    Logging fires once per CEM optimisation call (every cem_n_steps calls to
    get_cost), capturing the best candidate's predicted embedding, its
    predictor centroid, and the goal centroid (cached per unique goal).
    """

    def __init__(self, jepa: JEPA, cem_n_steps: int = 30, receding_steps_per_ep: int = 10):
        nn.Module.__init__(self)
        # Copy all sub-modules from the base JEPA
        self.encoder = jepa.encoder
        self.predictor = jepa.predictor
        self.action_encoder = jepa.action_encoder
        self.projector = jepa.projector
        self.pred_proj = jepa.pred_proj

        self._cem_n_steps = cem_n_steps
        self._receding_steps_per_ep = receding_steps_per_ep

        self._call_count: int = 0
        self._log: list[dict] = []
        self._goal_cache: dict[str, torch.Tensor] = {}      # last-layer centroid (1, D)
        self._goal_cache_all: dict[str, torch.Tensor] = {}  # all-layer centroids (1, L, D)

    # ------------------------------------------------------------------
    # Action dim helper (mirrors CentroidGoalJEPA._action_dim)
    # ------------------------------------------------------------------

    @property
    def _action_dim(self) -> int:
        return self.action_encoder.patch_embed.in_channels

    # ------------------------------------------------------------------
    # Single-centroid helper
    # ------------------------------------------------------------------

    def _compute_centroids(self, window: torch.Tensor) -> torch.Tensor:
        """
        Compute predictor centroids at the final token for all transformer layers.

        window : (N, HS, D)
        Returns: (N, L, D) — Jacobian row-sum at last token, all layers
        """
        N, HS, D = window.shape
        act_zero = torch.zeros(N, HS, self._action_dim, device=window.device)
        hook = PredictorMLPCentroidHook(self.predictor.transformer)
        with torch.inference_mode(False), torch.enable_grad():
            w_g = window.detach().clone().requires_grad_(True)
            act_emb = self.action_encoder(act_zero)
            out = self.predictor(w_g, act_emb)
            _ = out[:, -1].sum()
            c = hook.token_centroids(token_idx=-1)  # (N, L, D)
        hook.remove()
        return c  # (N, L, D)

    def _single_centroid(self, window: torch.Tensor) -> torch.Tensor:
        """Last-layer centroid only. window: (N, HS, D) → (N, D)."""
        return self._compute_centroids(window)[:, -1, :]

    # ------------------------------------------------------------------
    # Build context window (mirrors CentroidGoalJEPA._make_window)
    # ------------------------------------------------------------------

    @staticmethod
    def _make_window(prefix: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
        """
        Build a context window of length _HISTORY_SIZE ending with `last`.

        prefix : (N, T_pre, D)
        last   : (N, D)
        Returns: (N, HS, D) — left-padded from prefix when T_pre < HS-1
        """
        HS = _HISTORY_SIZE
        N, T_pre, D = prefix.shape
        need = HS - 1
        if T_pre >= need:
            pre = prefix[:, -need:, :]
        else:
            pad = prefix[:, :1, :].expand(N, need - T_pre, D)
            pre = torch.cat([pad, prefix], dim=1)
        return torch.cat([pre, last.unsqueeze(1)], dim=1)  # (N, HS, D)

    # ------------------------------------------------------------------
    # Override: get_cost
    # ------------------------------------------------------------------

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        cost = super().get_cost(info_dict, action_candidates)

        # Fire once per CEM optimisation call — at the final CEM iteration.
        # Calls are numbered 0, 1, ...; the last iteration of each optimisation
        # round is at index (cem_n_steps - 1) mod cem_n_steps.
        if self._call_count % self._cem_n_steps == self._cem_n_steps - 1:
            self._log_step(info_dict, cost)

        self._call_count += 1
        return cost

    # ------------------------------------------------------------------
    # Logging helper
    # ------------------------------------------------------------------

    def _log_step(self, info_dict: dict, cost: torch.Tensor) -> None:
        """
        Record per-layer and observed-state centroid statistics at each CEM step.

        Logs (per receding step):
          - emb_cost_best          : best MSE cost found by CEM
          - centroid_dist/cos_sim  : last-layer L2/cos between best plan endpoint and goal
          - pred/goal_centroid_norm: last-layer centroid norms (idea 5: norm gating)
          - per_layer_cos          : cosine similarity per predictor layer (idea 1, 6)
          - per_layer_dist         : L2 distance per layer (idea 1, 6)
          - obs_centroid_dist/cos  : current observed-state centroid vs goal (idea 2)
        """
        B = cost.shape[0]
        HS = _HISTORY_SIZE

        # ---- Best sample index and predicted trajectory ------------------
        best_idx = cost[0].argmin().item()
        predicted_emb = info_dict["predicted_emb"]   # (B, S, T, D)
        best_traj = predicted_emb[0, best_idx]        # (T, D)

        # Context window for best plan endpoint
        T_traj, D = best_traj.shape
        if T_traj >= HS:
            pred_win = best_traj[-HS:].unsqueeze(0)   # (1, HS, D)
        else:
            pad = best_traj[:1].expand(HS - T_traj, D)
            pred_win = torch.cat([pad, best_traj], dim=0).unsqueeze(0)

        # ---- Observed context --------------------------------------------
        ctx_raw = info_dict["emb"]
        ctx_emb = ctx_raw[:, 0] if ctx_raw.ndim == 4 else ctx_raw   # (B, T_hist, D)

        # Observed-state window: last HS frames of actual execution context
        T_ctx = ctx_emb.shape[1]
        if T_ctx >= HS:
            obs_win = ctx_emb[0:1, -HS:, :]
        else:
            pad = ctx_emb[0:1, :1, :].expand(1, HS - T_ctx, D)
            obs_win = torch.cat([pad, ctx_emb[0:1]], dim=1)

        # ---- Goal centroid (cached) --------------------------------------
        goal_raw = info_dict["goal_emb"]
        goal_emb_last = goal_raw.reshape(B, -1, goal_raw.shape[-1])[:, -1, :]  # (B, D)
        fingerprint = goal_emb_last[0, :4].tolist()
        fingerprint_key = str([round(v, 5) for v in fingerprint])

        if fingerprint_key not in self._goal_cache_all:
            ctx_prefix = ctx_emb[0:1, -(HS - 1):, :]
            goal_window = self._make_window(ctx_prefix, goal_emb_last[0:1])  # (1, HS, D)
            goal_c_all = self._compute_centroids(goal_window)                 # (1, L, D)
            self._goal_cache_all[fingerprint_key] = goal_c_all.detach()
            self._goal_cache[fingerprint_key] = goal_c_all[:, -1, :].detach()

        goal_c_all = self._goal_cache_all[fingerprint_key]   # (1, L, D)
        goal_c_last = self._goal_cache[fingerprint_key]       # (1, D)

        # ---- All-layer centroids for best plan endpoint ------------------
        pred_c_all = self._compute_centroids(pred_win)   # (1, L, D)
        pred_c_last = pred_c_all[:, -1, :]               # (1, D)

        # Per-layer cosine similarities and distances (ideas 1, 6)
        per_layer_cos = F.cosine_similarity(
            pred_c_all[0], goal_c_all[0], dim=-1          # (L,)
        ).tolist()
        per_layer_dist = (pred_c_all[0] - goal_c_all[0]).norm(dim=-1).tolist()  # (L,)

        # ---- Observed-state centroid (idea 2) ----------------------------
        obs_c_all = self._compute_centroids(obs_win)     # (1, L, D)
        obs_c_last = obs_c_all[:, -1, :]                 # (1, D)
        obs_centroid_cos = F.cosine_similarity(obs_c_last, goal_c_last, dim=-1).item()
        obs_centroid_dist = F.pairwise_distance(obs_c_last, goal_c_last, p=2).item()

        # ---- Scalar summary metrics (last layer) -------------------------
        emb_cost_best = cost[0, best_idx].item()
        centroid_dist = F.pairwise_distance(pred_c_last, goal_c_last, p=2).item()
        centroid_cos_sim = F.cosine_similarity(pred_c_last, goal_c_last, dim=-1).item()
        pred_centroid_norm = pred_c_last.norm().item()
        goal_centroid_norm = goal_c_last.norm().item()
        norm_ratio = pred_centroid_norm / (goal_centroid_norm + 1e-8)   # idea 5

        self._log.append({
            "fingerprint": fingerprint_key,
            "call_idx": self._call_count,
            "emb_cost_best": emb_cost_best,
            "centroid_dist": centroid_dist,
            "centroid_cos_sim": centroid_cos_sim,
            "pred_centroid_norm": pred_centroid_norm,
            "goal_centroid_norm": goal_centroid_norm,
            "norm_ratio": norm_ratio,
            "obs_centroid_dist": obs_centroid_dist,
            "obs_centroid_cos": obs_centroid_cos,
            "per_layer_cos": per_layer_cos,
            "per_layer_dist": per_layer_dist,
        })


# ---------------------------------------------------------------------------
# Eval boilerplate (copied from eval_autocorr.py)
# ---------------------------------------------------------------------------

def img_transform(cfg):
    return transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(**spt.data.dataset_stats.ImageNet),
        transforms.Resize(size=cfg.eval.img_size),
    ])


def get_episodes_length(dataset, episodes):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data("step_idx")
    return np.array([np.max(step_idx[episode_idx == ep_id]) + 1 for ep_id in episodes])


def get_dataset(cfg, dataset_name):
    dataset_path = Path(cfg.get("cache_dir") or swm.data.utils.get_cache_dir())
    return swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=cfg.dataset.keys_to_cache,
        cache_dir=dataset_path,
    )


def _resolve_ckpt(policy_name: str) -> Path:
    candidates = []
    stab = os.environ.get("STABLEWM_HOME", "")
    if stab:
        candidates.append(Path(stab) / policy_name / "lewm_object.ckpt")
        candidates.append(Path(stab) / policy_name.split("/")[0] / "lewm_object.ckpt")
    cache = swm.data.utils.get_cache_dir()
    candidates.append(Path(cache) / policy_name / "lewm_object.ckpt")
    candidates.append(Path(cache) / policy_name.split("/")[0] / "lewm_object.ckpt")
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find lewm_object.ckpt for policy '{policy_name}'.")


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def _build_episode_arrays(log: list[dict], episode_successes: list[int]) -> dict:
    """
    Group log entries by fingerprint (order of first appearance = episode order).
    Returns a dict with arrays shaped (n_episodes, n_steps) for each metric,
    plus a (n_episodes,) success array.

    Entries are zero-padded when an episode has fewer receding steps than the
    maximum observed, so that all rows have equal length.
    """
    # Determine episode order by first appearance of each fingerprint
    seen: dict[str, int] = {}
    for entry in log:
        fp = entry["fingerprint"]
        if fp not in seen:
            seen[fp] = len(seen)

    n_episodes = len(seen)

    # Group step entries per episode
    ep_steps: dict[int, list[dict]] = defaultdict(list)
    for entry in log:
        ep_idx = seen[entry["fingerprint"]]
        ep_steps[ep_idx].append(entry)

    # Determine max number of receding steps observed
    max_steps = max(len(v) for v in ep_steps.values()) if ep_steps else 0

    scalar_metrics = ("emb_cost_best", "centroid_dist", "centroid_cos_sim",
                      "pred_centroid_norm", "goal_centroid_norm", "norm_ratio",
                      "obs_centroid_dist", "obs_centroid_cos")
    arrays: dict[str, np.ndarray] = {m: np.full((n_episodes, max_steps), np.nan)
                                      for m in scalar_metrics}

    # Detect number of layers from first log entry
    n_layers = len(log[0].get("per_layer_cos", [])) if log else 0
    for l in range(n_layers):
        arrays[f"layer_{l}_cos"]  = np.full((n_episodes, max_steps), np.nan)
        arrays[f"layer_{l}_dist"] = np.full((n_episodes, max_steps), np.nan)

    for ep_idx, steps in ep_steps.items():
        for t, entry in enumerate(steps):
            for m in scalar_metrics:
                if m in entry:
                    arrays[m][ep_idx, t] = entry[m]
            for l, (cv, dv) in enumerate(zip(
                entry.get("per_layer_cos", []),
                entry.get("per_layer_dist", []),
            )):
                arrays[f"layer_{l}_cos"][ep_idx, t]  = cv
                arrays[f"layer_{l}_dist"][ep_idx, t] = dv

    # Align success labels: episode_successes may have more episodes than
    # unique fingerprints if some episodes produced zero log entries.
    n_success = len(episode_successes)
    if n_success >= n_episodes:
        success = np.array(episode_successes[:n_episodes], dtype=float)
    else:
        # Pad with NaN for missing episodes (should not normally happen)
        success = np.full(n_episodes, np.nan)
        success[:n_success] = episode_successes

    return {"arrays": arrays, "success": success, "max_steps": max_steps,
            "n_episodes": n_episodes, "n_layers": n_layers}


def _ttest_step(arr: np.ndarray, success: np.ndarray, step: int) -> dict:
    """
    Two-sample t-test comparing metric values at a given receding step
    between successful and failed episodes.
    """
    vals = arr[:, step]
    valid = ~np.isnan(vals) & ~np.isnan(success)
    s_vals = vals[valid & (success == 1)]
    f_vals = vals[valid & (success == 0)]
    if len(s_vals) < 2 or len(f_vals) < 2:
        return {"mean_success": np.nan, "mean_fail": np.nan,
                "t": np.nan, "p": np.nan}
    t, p = stats.ttest_ind(s_vals, f_vals, equal_var=False)
    return {"mean_success": float(s_vals.mean()),
            "mean_fail": float(f_vals.mean()),
            "t": float(t), "p": float(p)}


def _auc_from_steps(arr: np.ndarray, success: np.ndarray,
                    step_slice: slice) -> float:
    """
    AUC for predicting failure (label=0) from the mean of a metric over a
    slice of receding steps. Higher metric => higher chance of failure.
    """
    sub = arr[:, step_slice]
    mean_vals = np.nanmean(sub, axis=1)
    valid = ~np.isnan(mean_vals) & ~np.isnan(success)
    if valid.sum() < 2 or len(np.unique(success[valid])) < 2:
        return float("nan")
    # Predicting failure: success=0 is positive, so invert labels
    fail_labels = (success[valid] == 0).astype(int)
    try:
        return float(roc_auc_score(fail_labels, mean_vals[valid]))
    except Exception:
        return float("nan")


def _spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Spearman correlation between per-episode mean x and mean y."""
    valid = ~np.isnan(x) & ~np.isnan(y)
    if valid.sum() < 3:
        return float("nan"), float("nan")
    rho, p = stats.spearmanr(x[valid], y[valid])
    return float(rho), float(p)


def _normalised_trajectories(
    arr: np.ndarray, success: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    For success and fail groups: compute the mean normalised time-series.

    Normalisation: for each episode, divide values by the episode's own mean
    so trajectories from different episodes are on the same scale.
    """
    norm = arr / (np.nanmean(arr, axis=1, keepdims=True) + 1e-12)
    s_mask = success == 1
    f_mask = success == 0
    mean_s = np.nanmean(norm[s_mask], axis=0) if s_mask.any() else np.full(arr.shape[1], np.nan)
    mean_f = np.nanmean(norm[f_mask], axis=0) if f_mask.any() else np.full(arr.shape[1], np.nan)
    return mean_s, mean_f


def analyse_and_print(log: list[dict], episode_successes: list[int]) -> str:
    """Run all diagnostic analyses and return a formatted report string."""
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.preprocessing import StandardScaler

    lines = []

    def emit(s: str = "") -> None:
        print(s)
        lines.append(s)

    emit("\n" + "=" * 70)
    emit("PLANNING DIAGNOSTIC ANALYSIS")
    emit("=" * 70)

    if not log:
        emit("WARNING: no log entries were collected — nothing to analyse.")
        return "\n".join(lines)

    data = _build_episode_arrays(log, episode_successes)
    arrays   = data["arrays"]
    success  = data["success"]
    max_steps = data["max_steps"]
    n_episodes = data["n_episodes"]
    n_layers  = data["n_layers"]
    n_success = int((success == 1).sum())
    n_fail    = int((success == 0).sum())
    valid_ep  = ~np.isnan(success)

    emit(f"Episodes analysed  : {n_episodes}  (success={n_success}, fail={n_fail})")
    emit(f"Receding steps     : {max_steps}")
    emit(f"Predictor layers   : {n_layers}")
    emit(f"Log entries total  : {len(log)}")

    arrays["centroid_dissim"]     = 1.0 - arrays["centroid_cos_sim"]
    arrays["obs_centroid_dissim"] = 1.0 - arrays["obs_centroid_cos"]

    # ------------------------------------------------------------------
    # 1. Scalar per-step statistics (success vs fail)
    # ------------------------------------------------------------------
    emit("\n--- 1. Per-step statistics (success vs fail) ---")
    for metric in ("emb_cost_best", "centroid_dist", "centroid_cos_sim",
                   "obs_centroid_dist", "norm_ratio"):
        if np.all(np.isnan(arrays.get(metric, np.array([np.nan])))):
            continue
        emit(f"\n  Metric: {metric}")
        emit(f"  {'Step':>4}  {'Mean(S)':>10}  {'Mean(F)':>10}  {'t':>8}  {'p':>8}")
        for t in range(max_steps):
            r = _ttest_step(arrays[metric], success, t)
            emit(f"  {t:>4}  {r['mean_success']:>10.4f}  {r['mean_fail']:>10.4f}"
                 f"  {r['t']:>8.3f}  {r['p']:>8.4f}")

    # ------------------------------------------------------------------
    # 2. AUC for predicting failure (scalar metrics)
    # ------------------------------------------------------------------
    emit("\n--- 2. AUC for predicting failure (scalar metrics) ---")
    early_end = min(4, max_steps)
    full_end  = max_steps
    for label, metric in (
        ("emb_cost_best",              "emb_cost_best"),
        ("centroid_dist",              "centroid_dist"),
        ("centroid_cos_sim (1-cos)",   "centroid_dissim"),
        ("obs_centroid_dist",          "obs_centroid_dist"),
        ("obs_centroid_cos (1-cos)",   "obs_centroid_dissim"),
        ("norm_ratio",                 "norm_ratio"),
    ):
        if metric not in arrays:
            continue
        auc_e = _auc_from_steps(arrays[metric], success, slice(0, early_end))
        auc_f = _auc_from_steps(arrays[metric], success, slice(0, full_end))
        emit(f"  {label:<30}  AUC(early)={auc_e:.4f}  AUC(full)={auc_f:.4f}")

    # ------------------------------------------------------------------
    # 3. Spearman ρ vs success (per-episode means)
    # ------------------------------------------------------------------
    emit("\n--- 3. Spearman ρ vs success ---")
    for label, metric in (
        ("emb_cost_best",   "emb_cost_best"),
        ("centroid_dist",   "centroid_dist"),
        ("centroid_cos_sim","centroid_cos_sim"),
        ("obs_centroid_dist","obs_centroid_dist"),
        ("norm_ratio",      "norm_ratio"),
    ):
        if metric not in arrays:
            continue
        mean_val = np.nanmean(arrays[metric], axis=1)
        rho, p = _spearman(mean_val[valid_ep], success[valid_ep])
        emit(f"  {label:<25}  ρ = {rho:+.4f},  p = {p:.4f}")

    # ------------------------------------------------------------------
    # 4. Per-layer AUC (idea 1)
    # ------------------------------------------------------------------
    if n_layers > 0:
        emit("\n--- 4. Per-layer centroid AUC for predicting failure (idea 1) ---")
        emit(f"  {'Layer':>6}  {'AUC(dist)':>10}  {'AUC(cos)':>10}  {'ρ_dist':>8}  {'ρ_cos':>8}")
        best_layer_auc, best_layer_idx = 0.0, -1
        for l in range(n_layers):
            auc_d = _auc_from_steps(arrays[f"layer_{l}_dist"], success,
                                    slice(0, full_end))
            # cos similarity: higher = better, invert for failure AUC
            auc_c = _auc_from_steps(1.0 - arrays[f"layer_{l}_cos"], success,
                                    slice(0, full_end))
            mean_d = np.nanmean(arrays[f"layer_{l}_dist"], axis=1)
            mean_c = np.nanmean(arrays[f"layer_{l}_cos"],  axis=1)
            rho_d, _ = _spearman(mean_d[valid_ep], success[valid_ep])
            rho_c, _ = _spearman(mean_c[valid_ep], success[valid_ep])
            emit(f"  L{l:<5}  {auc_d:>10.4f}  {auc_c:>10.4f}  {rho_d:>8.4f}  {rho_c:>8.4f}")
            if auc_d > best_layer_auc:
                best_layer_auc = auc_d
                best_layer_idx = l
        emit(f"\n  Best single layer: L{best_layer_idx} (AUC={best_layer_auc:.4f})")

        # Logistic probe on all-layer cos profile
        emit("\n  Logistic probe (all-layer cos_sim profile → success label):")
        # Build feature matrix: (n_episodes, n_layers) using full-episode means
        X_layers = np.stack(
            [np.nanmean(arrays[f"layer_{l}_cos"], axis=1) for l in range(n_layers)],
            axis=1
        )
        y_ep = success.copy()
        valid_mask = ~np.isnan(X_layers).any(axis=1) & ~np.isnan(y_ep)
        if valid_mask.sum() >= 10 and len(np.unique(y_ep[valid_mask])) == 2:
            from sklearn.model_selection import cross_val_score
            pipe_X = StandardScaler().fit_transform(X_layers[valid_mask])
            clf = LogisticRegressionCV(cv=5, max_iter=500, scoring="roc_auc")
            scores = cross_val_score(clf, pipe_X, y_ep[valid_mask].astype(int),
                                     cv=5, scoring="roc_auc")
            emit(f"    CV AUC (5-fold) = {scores.mean():.4f} ± {scores.std():.4f}")
            emit(f"    vs best single layer AUC = {best_layer_auc:.4f}")
        else:
            emit("    Insufficient data for logistic probe.")

    # ------------------------------------------------------------------
    # 5. Cross-layer correlation structure (idea 6)
    # ------------------------------------------------------------------
    if n_layers > 1:
        emit("\n--- 5. Cross-layer centroid correlation structure (idea 6) ---")
        # Per-episode mean cos_sim per layer → (n_episodes, n_layers)
        profiles = np.stack(
            [np.nanmean(arrays[f"layer_{l}_cos"], axis=1) for l in range(n_layers)],
            axis=1
        )
        valid_rows = ~np.isnan(profiles).any(axis=1)
        if valid_rows.sum() >= 5:
            C = np.corrcoef(profiles[valid_rows].T)   # (L, L)
            # Mean off-diagonal correlation = how coherent layer responses are
            mask = ~np.eye(n_layers, dtype=bool)
            mean_offdiag = C[mask].mean()
            emit(f"  Mean off-diagonal layer correlation: {mean_offdiag:.4f}")
            emit(f"  (1.0 = all layers move together; ~0 = layers diverge independently)")
            emit(f"\n  Correlation matrix (rounded to 2 dp):")
            header = "       " + "".join(f"  L{l:<3}" for l in range(n_layers))
            emit(header)
            for i in range(n_layers):
                row = f"  L{i:<4} " + "".join(f" {C[i,j]:5.2f}" for j in range(n_layers))
                emit(row)

            # Split by success/fail
            s_mask = valid_rows & (success == 1)
            f_mask = valid_rows & (success == 0)
            if s_mask.sum() >= 3 and f_mask.sum() >= 3:
                C_s = np.corrcoef(profiles[s_mask].T)
                C_f = np.corrcoef(profiles[f_mask].T)
                frob_diff = np.linalg.norm(C_s - C_f, ord='fro')
                emit(f"\n  Frobenius distance between success/fail correlation matrices: {frob_diff:.4f}")
                emit(f"  Mean off-diag (success): {C_s[mask].mean():.4f}")
                emit(f"  Mean off-diag (fail):    {C_f[mask].mean():.4f}")

    # ------------------------------------------------------------------
    # 6. Observed-state centroid trajectory (idea 2)
    # ------------------------------------------------------------------
    emit("\n--- 6. Observed-state centroid compass (idea 2) ---")
    emit("  (tracks whether actual execution navigates toward goal in centroid space)")
    emit(f"\n  {'Step':>4}  {'Mean dist (S)':>14}  {'Mean dist (F)':>14}  "
         f"{'Mean cos (S)':>13}  {'Mean cos (F)':>13}")
    for t in range(max_steps):
        r_d = _ttest_step(arrays["obs_centroid_dist"], success, t)
        r_c = _ttest_step(arrays["obs_centroid_cos"],  success, t)
        emit(f"  {t:>4}  {r_d['mean_success']:>14.4f}  {r_d['mean_fail']:>14.4f}  "
             f"{r_c['mean_success']:>13.4f}  {r_c['mean_fail']:>13.4f}")

    # ------------------------------------------------------------------
    # 7. Centroid norm ratio analysis (idea 5)
    # ------------------------------------------------------------------
    emit("\n--- 7. Centroid norm ratio analysis (idea 5) ---")
    emit("  (pred_centroid_norm / goal_centroid_norm; <1 = flat predictor landscape)")
    mean_norm_ratio = np.nanmean(arrays["norm_ratio"], axis=1)
    auc_nr = _auc_from_steps(1.0 / (arrays["norm_ratio"] + 1e-8), success,
                              slice(0, full_end))
    rho_nr, p_nr = _spearman(mean_norm_ratio[valid_ep], success[valid_ep])
    emit(f"  AUC (low norm_ratio → failure): {auc_nr:.4f}")
    emit(f"  Spearman ρ (norm_ratio vs success) = {rho_nr:+.4f},  p = {p_nr:.4f}")
    for t in range(max_steps):
        r = _ttest_step(arrays["norm_ratio"], success, t)
        emit(f"  step={t}  Mean(S)={r['mean_success']:.4f}  Mean(F)={r['mean_fail']:.4f}"
             f"  t={r['t']:.3f}  p={r['p']:.4f}")

    emit("\n" + "=" * 70)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main evaluation entry point
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="./config/eval", config_name="pusht")
def run(cfg: DictConfig):
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget
    ), "Planning horizon must be <= eval_budget"

    # Hardcoded defaults matching the config described in the docstring
    cem_n_steps: int = 30
    receding_steps_per_ep: int = 10  # eval_budget / (horizon * action_block) = 50 / (10*5) = 10

    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))

    transform = {
        "pixels": img_transform(cfg),
        "goal": img_transform(cfg),
    }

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

    if policy_name != "random":
        ckpt_path = _resolve_ckpt(policy_name)
        print(f"Loading model from {ckpt_path}")
        jepa = load_model(str(ckpt_path), device="cuda")
        model = DiagnosticJEPA(
            jepa,
            cem_n_steps=cem_n_steps,
            receding_steps_per_ep=receding_steps_per_ep,
        )
        model = model.to("cuda").eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        print(f"cem_n_steps={cem_n_steps}, receding_steps_per_ep={receding_steps_per_ep}")

        config = swm.PlanConfig(**cfg.plan_config)
        solver = hydra.utils.instantiate(cfg.solver, model=model)
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=config, process=process, transform=transform
        )
    else:
        model = None
        policy = swm.policy.RandomPolicy()

    stablewm_home = os.environ.get("STABLEWM_HOME", "")
    results_path = Path(stablewm_home) if stablewm_home else Path(swm.data.utils.get_cache_dir())

    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    max_start_per_row = np.array(
        [max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)]
    )
    valid_mask = dataset.get_col_data("step_idx") <= max_start_per_row
    valid_indices = np.nonzero(valid_mask)[0]
    print(valid_mask.sum(), "valid starting points found for evaluation.")

    g = np.random.default_rng(cfg.seed)
    random_episode_indices = np.sort(
        valid_indices[g.choice(len(valid_indices) - 1, size=cfg.eval.num_eval, replace=False)]
    )

    eval_episodes = dataset.get_row_data(random_episode_indices)[col_name]
    eval_start_idx = dataset.get_row_data(random_episode_indices)["step_idx"]

    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError("Not enough episodes with sufficient length for evaluation.")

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

    # Keep episode_successes for correlation analysis
    episode_successes: list[int] = metrics.get("episode_successes", [])

    metrics_display = {k: v for k, v in metrics.items() if k not in ("seeds",)}
    print(metrics_display)

    # ------------------------------------------------------------------
    # Post-evaluation analysis
    # ------------------------------------------------------------------
    analysis_text = ""
    if model is not None and model._log:
        analysis_text = analyse_and_print(model._log, episode_successes)
    elif model is not None:
        print("WARNING: model._log is empty — no centroid statistics were collected.")

    # ------------------------------------------------------------------
    # Write results
    # ------------------------------------------------------------------
    out_path = results_path / cfg.output.filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a") as f:
        f.write("\n==== CONFIG ====\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write(f"cem_n_steps: {cem_n_steps}\n")
        f.write(f"receding_steps_per_ep: {receding_steps_per_ep}\n")
        f.write("\n==== RESULTS ====\n")
        f.write(f"metrics: {metrics_display}\n")
        f.write(f"evaluation_time: {elapsed} seconds\n")
        if analysis_text:
            f.write("\n==== DIAGNOSTIC ANALYSIS ====\n")
            f.write(analysis_text)
            f.write("\n")


if __name__ == "__main__":
    run()
