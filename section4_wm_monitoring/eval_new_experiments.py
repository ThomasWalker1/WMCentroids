"""
Experiments E1–E5: extending centroid diagnostics beyond the predictor.

E1  Encoder MLP centroids — per-layer ViT centroid cosine similarity between
    the current observation and the goal observation.  Does perception-level
    geometry predict failure independently of the predictor?

E2  Encoder vs. predictor attribution — offline 2-D analysis of (enc_L0_cos,
    pred_L0_cos) per episode, classifying failures into perception-failure /
    planning-failure / compound-failure quadrants.

E3  Rollout centroid total variation — the predictor centroid is computed at
    each step of the H-step best-plan trajectory.  High TV ⇒ the predictor
    jumps between incompatible local experts within the plan.

E4  Action centroid norm — the Jacobian row-sum of the predictor output w.r.t.
    the action embedding at the last token.  Low norm ⇒ the predictor is
    action-insensitive at this state; no plan can help.

E5  Post-execution calibration — at each planning step we store the predicted
    endpoint centroid.  At the next planning step we compare the current
    observed-state centroid to that stored prediction: high mismatch ⇒ the
    predictor's geometric prediction was wrong.

Usage:
    python eval_new_experiments.py --config-name=pusht policy=pusht/lewm solver=cem \\
        "plan_config.horizon=5" "plan_config.action_block=5" \\
        "eval.num_eval=100" "eval.goal_offset_steps=25" \\
        "output.filename=pusht/new_exp_indist.txt"

    python eval_new_experiments.py --config-name=pusht policy=pusht/lewm solver=cem \\
        "plan_config.horizon=10" "plan_config.action_block=5" \\
        "eval.num_eval=100" "eval.goal_offset_steps=75" \\
        "output.filename=pusht/new_exp_ood.txt"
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

from centroids import load_model, PredictorMLPCentroidHook, ViTMLPCentroidHook
from jepa import JEPA
from eval_planning_diagnostic import (
    DiagnosticJEPA,
    img_transform,
    get_dataset,
    get_episodes_length,
    _resolve_ckpt,
    _auc_from_steps,
    _spearman,
    _ttest_step,
)

_HISTORY_SIZE = 3


# ---------------------------------------------------------------------------
# ExtendedDiagnosticJEPA
# ---------------------------------------------------------------------------

class ExtendedDiagnosticJEPA(DiagnosticJEPA):
    """
    Extends DiagnosticJEPA with instrumentation for E1–E5.

    Additional fields logged per planning step (appended to the same entry dict
    that DiagnosticJEPA already logs):

        enc_per_layer_cos  : list[float]  — encoder centroid cos per ViT layer (E1)
        rollout_tv_l2      : float        — mean L2 TV over rollout steps (E3)
        rollout_tv_cos     : float        — mean (1-cos) TV over rollout steps (E3)
        rollout_end_start_cos : float     — cos between endpoint and start centroids (E3)
        action_centroid_norm : float      — ||∇_actEmb  Σ_d pred_out[-1,d]||  (E4)
        calibration_cos    : list[float]  — cos(obs_c_t, pred_c_{t-1}) per layer (E5)
    """

    def __init__(
        self,
        jepa: JEPA,
        cem_n_steps: int = 30,
        receding_steps_per_ep: int = 10,
    ):
        super().__init__(jepa, cem_n_steps, receding_steps_per_ep)
        # E1: cache goal encoder centroids by goal fingerprint
        self._enc_goal_cache: dict[str, torch.Tensor | None] = {}
        # E5: previous step's predicted centroid (raw vectors) per fingerprint
        self._prev_pred_c_raw: dict[str, torch.Tensor] = {}
        # E5b: previous step's predicted embedding (mean-pooled) per fingerprint
        self._prev_pred_emb: dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------
    # E1 helpers
    # ------------------------------------------------------------------

    def _extract_pixels(self, info_dict: dict, key: str) -> torch.Tensor | None:
        """
        Extract a single (1, C, H, W) pixel tensor from info_dict[key].

        info_dict tensors are broadcast to (B, S, ...) by the CEM planner.
        We take batch=0, sample=0, last-frame (if temporal).
        """
        t = info_dict.get(key)
        if t is None:
            return None
        # Strip B=0
        t = t[0]
        # Strip S=0 if present (anything ≥4-D still needs stripping)
        if t.ndim >= 4 and t.shape[0] not in (1, 3):
            # Likely (S, ...) — strip sample dim
            t = t[0]
        # If still (T, C, H, W) take last frame
        if t.ndim == 4:
            t = t[-1]
        # Now (C, H, W)
        return t.unsqueeze(0)  # (1, C, H, W)

    def _compute_encoder_centroids(self, pixels: torch.Tensor) -> torch.Tensor:
        """
        pixels: (1, C, H, W) on model device.
        Returns (1, L_enc, D_enc).
        """
        vit_model = self.encoder          # HF ViTModel
        vit_enc = vit_model.encoder       # ViTEncoder (.layer)
        hook = ViTMLPCentroidHook(vit_enc)
        with torch.inference_mode(False), torch.enable_grad():
            pix = pixels.detach().clone().requires_grad_(True)
            out = vit_model(pix, interpolate_pos_encoding=True)
            _ = out.last_hidden_state[:, 0].sum()
            centroids = hook.cls_centroids()  # (1, L_enc, D_enc)
        hook.remove()
        return centroids  # already detached inside cls_centroids

    # ------------------------------------------------------------------
    # E3 helper
    # ------------------------------------------------------------------

    def _compute_rollout_tv(self, best_traj: torch.Tensor) -> dict:
        """
        Compute predictor centroids at every step of the best-plan trajectory
        and return total-variation metrics.

        best_traj: (T, D) — the full embedding trajectory (context + predictions).
        All T windows are batched into one predictor forward+backward pass.
        """
        HS = _HISTORY_SIZE
        T, D = best_traj.shape
        if T < 2:
            return {
                "rollout_tv_l2": float("nan"),
                "rollout_tv_cos": float("nan"),
                "rollout_end_start_cos": float("nan"),
                "rollout_n_steps": T,
            }

        # Build all T sliding windows of length HS — shape (T, HS, D)
        windows = []
        for t in range(T):
            start = max(0, t - HS + 1)
            win = best_traj[start : t + 1]           # (<= HS, D)
            if win.shape[0] < HS:
                pad = win[:1].expand(HS - win.shape[0], D)
                win = torch.cat([pad, win], dim=0)   # (HS, D)
            windows.append(win)
        windows_batch = torch.stack(windows, dim=0)  # (T, HS, D)

        # One batched centroid computation (T forward+backward passes fused)
        c_all = self._compute_centroids(windows_batch)  # (T, L, D)
        c_all = c_all.cpu().float()

        # L2 total variation (mean over layers, sum over steps, then normalise)
        tv_l2 = 0.0
        tv_cos = 0.0
        for t in range(1, T):
            diff = c_all[t] - c_all[t - 1]                           # (L, D)
            tv_l2 += diff.norm(dim=-1).mean().item()
            cos_t = F.cosine_similarity(
                c_all[t].unsqueeze(0), c_all[t - 1].unsqueeze(0), dim=-1
            ).mean().item()
            tv_cos += 1.0 - cos_t

        n = T - 1
        end_start_cos = F.cosine_similarity(
            c_all[-1].unsqueeze(0), c_all[0].unsqueeze(0), dim=-1
        ).mean().item()

        return {
            "rollout_tv_l2": tv_l2 / n,
            "rollout_tv_cos": tv_cos / n,
            "rollout_end_start_cos": end_start_cos,
            "rollout_n_steps": T,
        }

    # ------------------------------------------------------------------
    # E4 helper
    # ------------------------------------------------------------------

    def _compute_action_centroid_norm(self, pred_win: torch.Tensor) -> float:
        """
        pred_win: (1, HS, D) — detached state embedding window.

        Returns ||∇_{act_emb[:,-1,:]} Σ_d predictor(pred_win, act_emb)[-1,d]||.
        This measures how much the final predicted embedding would change if the
        action embedding were shifted (in its most sensitive direction).
        """
        HS = pred_win.shape[1]
        act_zero = torch.zeros(1, HS, self._action_dim, device=pred_win.device)

        with torch.inference_mode(False), torch.enable_grad():
            emb = pred_win.detach().clone()
            with torch.no_grad():
                act_emb_raw = self.action_encoder(act_zero)
            # Make the action embedding a leaf so we can differentiate w.r.t. it
            act_emb = act_emb_raw.detach().clone().requires_grad_(True)

            out = self.predictor(emb, act_emb)           # (1, HS, D)
            grad = torch.autograd.grad(
                outputs=out[:, -1, :].sum(),
                inputs=act_emb,
                create_graph=False,
            )[0]                                          # (1, HS, A_emb_dim)

        return grad[0, -1, :].norm().item()

    # ------------------------------------------------------------------
    # Override _log_step
    # ------------------------------------------------------------------

    def _log_step(self, info_dict: dict, cost: torch.Tensor) -> None:
        # Let the parent handle its existing metrics
        super()._log_step(info_dict, cost)
        entry = self._log[-1]
        fp = entry["fingerprint"]

        HS = _HISTORY_SIZE
        best_idx = cost[0].argmin().item()
        predicted_emb = info_dict["predicted_emb"]          # (B, S, T, D)
        best_traj = predicted_emb[0, best_idx]              # (T, D)
        T_traj, D = best_traj.shape

        # Pred-window (last HS frames of best trajectory)
        if T_traj >= HS:
            pred_win = best_traj[-HS:].unsqueeze(0)         # (1, HS, D)
        else:
            pad = best_traj[:1].expand(HS - T_traj, D)
            pred_win = torch.cat([pad, best_traj], dim=0).unsqueeze(0)

        # ---- E1: encoder centroids ----------------------------------------
        device = next(self.parameters()).device
        obs_pixels = self._extract_pixels(info_dict, "pixels")
        enc_per_layer_cos: list[float] = []
        if obs_pixels is not None:
            obs_pixels = obs_pixels.to(device)
            obs_enc_c = self._compute_encoder_centroids(obs_pixels)  # (1, L_enc, D_enc)

            if fp not in self._enc_goal_cache:
                goal_pixels = self._extract_pixels(info_dict, "goal")
                if goal_pixels is not None:
                    goal_pixels = goal_pixels.to(device)
                    gc = self._compute_encoder_centroids(goal_pixels)
                    self._enc_goal_cache[fp] = gc.detach()
                else:
                    self._enc_goal_cache[fp] = None

            goal_enc_c = self._enc_goal_cache[fp]
            if goal_enc_c is not None:
                enc_per_layer_cos = F.cosine_similarity(
                    obs_enc_c[0], goal_enc_c[0], dim=-1   # (L_enc,)
                ).tolist()
        entry["enc_per_layer_cos"] = enc_per_layer_cos

        # ---- E3: rollout centroid TV ---------------------------------------
        tv_metrics = self._compute_rollout_tv(best_traj)
        entry.update(tv_metrics)

        # ---- E4: action centroid norm -------------------------------------
        entry["action_centroid_norm"] = self._compute_action_centroid_norm(
            pred_win.detach()
        )

        # ---- E5: calibration — obs_c_t vs prev-step pred_c ----------------
        # Recompute raw obs centroid vectors (parent only stores cosine vs goal)
        ctx_raw = info_dict["emb"]
        ctx_emb = ctx_raw[:, 0] if ctx_raw.ndim == 4 else ctx_raw
        T_ctx = ctx_emb.shape[1]
        if T_ctx >= HS:
            obs_win = ctx_emb[0:1, -HS:, :]
        else:
            pad = ctx_emb[0:1, :1, :].expand(1, HS - T_ctx, D)
            obs_win = torch.cat([pad, ctx_emb[0:1]], dim=1)

        obs_c_raw = self._compute_centroids(obs_win.detach())   # (1, L, D)
        pred_c_raw = self._compute_centroids(pred_win.detach())  # (1, L, D)

        if fp in self._prev_pred_c_raw:
            prev = self._prev_pred_c_raw[fp]                     # (1, L, D)
            calib_cos = F.cosine_similarity(
                obs_c_raw[0], prev[0], dim=-1                    # (L,)
            ).tolist()
        else:
            L_pred = obs_c_raw.shape[1]
            calib_cos = [float("nan")] * L_pred
        entry["calibration_cos"] = calib_cos

        # Store current pred centroid for next step's E5 comparison
        self._prev_pred_c_raw[fp] = pred_c_raw.detach()

        # ---- E5b: activation calibration — obs_emb_t vs prev-step pred_emb -----
        # Mean-pool the last frame of the context/prediction windows
        obs_emb_t  = obs_win[0, -1].detach()          # (D,)
        pred_emb_t = pred_win[0, -1].detach()          # (D,)
        if fp in self._prev_pred_emb:
            calib_act_cos = float(F.cosine_similarity(
                obs_emb_t.unsqueeze(0), self._prev_pred_emb[fp].unsqueeze(0)
            ).item())
        else:
            calib_act_cos = float("nan")
        entry["calibration_act_cos"] = calib_act_cos
        self._prev_pred_emb[fp] = pred_emb_t


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def _build_ext_arrays(log: list[dict], episode_successes: list[int]) -> dict:
    """
    Build per-episode arrays for the new E1–E5 metrics alongside the
    standard scalar metrics already produced by DiagnosticJEPA.
    """
    seen: dict[str, int] = {}
    for e in log:
        fp = e["fingerprint"]
        if fp not in seen:
            seen[fp] = len(seen)

    n_ep = len(seen)
    ep_steps: dict[int, list[dict]] = defaultdict(list)
    for e in log:
        ep_steps[seen[e["fingerprint"]]].append(e)

    max_steps = max(len(v) for v in ep_steps.values()) if ep_steps else 0
    n_pred_layers = len(log[0].get("per_layer_cos", [])) if log else 0
    n_enc_layers = len(log[0].get("enc_per_layer_cos", [])) if log else 0
    n_calib_layers = len(log[0].get("calibration_cos", [])) if log else 0
    # activation_goal_code_cos_per_layer comes from DictionaryDiagnosticJEPA (FD5)
    n_act_layers = 0
    for e in log:
        pl = e.get("activation_goal_code_cos_per_layer", [])
        if pl:
            n_act_layers = len(pl)
            break

    # Scalar arrays
    scalar_keys = [
        "emb_cost_best", "centroid_cos_sim", "rollout_tv_l2", "rollout_tv_cos",
        "rollout_end_start_cos", "action_centroid_norm",
    ]
    arrs: dict[str, np.ndarray] = {
        k: np.full((n_ep, max_steps), np.nan) for k in scalar_keys
    }
    # Per-layer arrays
    for l in range(n_pred_layers):
        arrs[f"pred_L{l}_cos"] = np.full((n_ep, max_steps), np.nan)
    for l in range(n_enc_layers):
        arrs[f"enc_L{l}_cos"] = np.full((n_ep, max_steps), np.nan)
    for l in range(n_calib_layers):
        arrs[f"calib_L{l}_cos"] = np.full((n_ep, max_steps), np.nan)
    arrs["calib_act_cos"] = np.full((n_ep, max_steps), np.nan)
    for l in range(n_act_layers):
        arrs[f"activation_goal_code_cos_L{l}"] = np.full((n_ep, max_steps), np.nan)

    for ep_idx, steps in ep_steps.items():
        for t, e in enumerate(steps):
            for k in scalar_keys:
                if k in e and not (isinstance(e[k], float) and np.isnan(e[k])):
                    arrs[k][ep_idx, t] = e[k]
            for l, v in enumerate(e.get("per_layer_cos", [])):
                arrs[f"pred_L{l}_cos"][ep_idx, t] = v
            for l, v in enumerate(e.get("enc_per_layer_cos", [])):
                arrs[f"enc_L{l}_cos"][ep_idx, t] = v
            for l, v in enumerate(e.get("calibration_cos", [])):
                if not np.isnan(v):
                    arrs[f"calib_L{l}_cos"][ep_idx, t] = v
            act_v = e.get("calibration_act_cos", float("nan"))
            if not (isinstance(act_v, float) and np.isnan(act_v)):
                arrs["calib_act_cos"][ep_idx, t] = act_v
            for l, v in enumerate(e.get("activation_goal_code_cos_per_layer", [])):
                if not (isinstance(v, float) and np.isnan(v)):
                    arrs[f"activation_goal_code_cos_L{l}"][ep_idx, t] = v

    n_s = len(episode_successes)
    success = np.full(n_ep, np.nan)
    success[:min(n_s, n_ep)] = episode_successes[:min(n_s, n_ep)]

    return {
        "arrs": arrs,
        "success": success,
        "n_ep": n_ep,
        "max_steps": max_steps,
        "n_pred_layers": n_pred_layers,
        "n_enc_layers": n_enc_layers,
        "n_calib_layers": n_calib_layers,
        "n_act_layers": n_act_layers,
    }


def _step_stats(arr: np.ndarray, success: np.ndarray, step: int) -> dict:
    """Like _ttest_step but reports group means even if one group is empty."""
    vals = arr[:, step]
    valid = ~np.isnan(vals) & ~np.isnan(success)
    s_vals = vals[valid & (success == 1)]
    f_vals = vals[valid & (success == 0)]
    ms = float(np.nanmean(s_vals)) if len(s_vals) > 0 else float("nan")
    mf = float(np.nanmean(f_vals)) if len(f_vals) > 0 else float("nan")
    from scipy import stats as _stats
    if len(s_vals) >= 2 and len(f_vals) >= 2:
        t, p = _stats.ttest_ind(s_vals, f_vals, equal_var=False)
    else:
        t, p = float("nan"), float("nan")
    return {"mean_success": ms, "mean_fail": mf, "t": float(t), "p": float(p)}


def analyse_extended(log: list[dict], episode_successes: list[int]) -> str:
    lines: list[str] = []

    def emit(s: str = "") -> None:
        print(s)
        lines.append(s)

    emit("\n" + "=" * 70)
    emit("NEW EXPERIMENTS ANALYSIS (E1–E5)")
    emit("=" * 70)

    if not log:
        emit("WARNING: empty log.")
        return "\n".join(lines)

    data = _build_ext_arrays(log, episode_successes)
    arrs = data["arrs"]
    suc = data["success"]
    n_ep = data["n_ep"]
    max_s = data["max_steps"]
    n_pl = data["n_pred_layers"]
    n_el = data["n_enc_layers"]
    n_cl = data["n_calib_layers"]
    valid = ~np.isnan(suc)
    n_suc = int((suc == 1).sum())
    n_fail = int((suc == 0).sum())

    emit(f"Episodes: {n_ep}  success={n_suc}  fail={n_fail}  "
         f"pred_layers={n_pl}  enc_layers={n_el}")

    full = slice(0, max_s)

    # ------------------------------------------------------------------
    # Reference baseline: emb_cost and pred_L0_cos
    # ------------------------------------------------------------------
    emit("\n--- Baseline reference ---")
    for label, key, invert in [
        ("emb_cost (1-cos proxy → flip)", "emb_cost_best", False),
        ("pred_L0_cos (↑ = success)", f"pred_L0_cos", True),
    ]:
        if key not in arrs:
            continue
        arr = arrs[key]
        mean_v = np.nanmean(arr, axis=1)
        fail_lbl = (suc[valid] == 0).astype(int)
        vals = (-mean_v[valid]) if invert else mean_v[valid]
        valid_v = ~np.isnan(vals)
        auc = float("nan")
        if valid_v.sum() >= 2 and len(np.unique(fail_lbl[valid_v])) == 2:
            auc = float(roc_auc_score(fail_lbl[valid_v], vals[valid_v]))
        rho, p = _spearman(mean_v[valid], suc[valid])
        emit(f"  {label:<40}  AUC={auc:.4f}  ρ={rho:+.4f}  p={p:.4f}")

    # ------------------------------------------------------------------
    # E1: encoder centroid per-layer AUC
    # ------------------------------------------------------------------
    emit("\n--- E1: Encoder centroid AUC (per ViT layer) ---")
    if n_el == 0:
        emit("  No encoder centroid data collected (goal pixels unavailable?).")
    else:
        emit(f"  {'Layer':>6}  {'AUC(1-cos)':>11}  {'ρ':>8}  {'p':>8}  "
             f"{'Mean(S)':>9}  {'Mean(F)':>9}")
        best_enc_auc, best_enc_layer = 0.0, -1
        for l in range(n_el):
            arr = arrs[f"enc_L{l}_cos"]
            mean_v = np.nanmean(arr, axis=1)
            fail_lbl = (suc[valid] == 0).astype(int)
            # Higher cos = more similar to goal = likely success → flip for failure AUC
            vals = -mean_v[valid]
            valid_v = ~np.isnan(vals)
            auc = float("nan")
            if valid_v.sum() >= 2 and len(np.unique(fail_lbl[valid_v])) == 2:
                auc = float(roc_auc_score(fail_lbl[valid_v], vals[valid_v]))
            rho, p = _spearman(mean_v[valid], suc[valid])
            ms = float(np.nanmean(arr[suc == 1]))
            mf = float(np.nanmean(arr[suc == 0]))
            emit(f"  L{l:<5}  {auc:>11.4f}  {rho:>8.4f}  {p:>8.4f}  "
                 f"{ms:>9.4f}  {mf:>9.4f}")
            if not np.isnan(auc) and auc > best_enc_auc:
                best_enc_auc = auc
                best_enc_layer = l
        if best_enc_layer >= 0:
            emit(f"\n  Best encoder layer: L{best_enc_layer} (AUC={best_enc_auc:.4f})")

    # ------------------------------------------------------------------
    # E2: encoder vs predictor attribution
    # ------------------------------------------------------------------
    emit("\n--- E2: Encoder vs. predictor failure attribution ---")
    if n_el > 0 and n_pl > 0:
        enc_arr = arrs.get("enc_L0_cos")
        pred_arr = arrs.get("pred_L0_cos")
        if enc_arr is not None and pred_arr is not None:
            enc_mean = np.nanmean(enc_arr, axis=1)
            pred_mean = np.nanmean(pred_arr, axis=1)

            # Median-split thresholds on the full population
            enc_thresh = float(np.nanmedian(enc_mean))
            pred_thresh = float(np.nanmedian(pred_mean))

            emit(f"  Split thresholds: enc_L0_cos={enc_thresh:.4f}  "
                 f"pred_L0_cos={pred_thresh:.4f}")
            emit(f"\n  {'Quadrant':<38}  {'Total':>6}  {'Success':>8}  {'Failure':>8}  {'SR%':>6}")

            quadrants = {
                "enc_high / pred_high (healthy)": (enc_mean >= enc_thresh) & (pred_mean >= pred_thresh),
                "enc_high / pred_low  (planning fail)": (enc_mean >= enc_thresh) & (pred_mean < pred_thresh),
                "enc_low  / pred_high (perception fail)": (enc_mean < enc_thresh) & (pred_mean >= pred_thresh),
                "enc_low  / pred_low  (compound fail)": (enc_mean < enc_thresh) & (pred_mean < pred_thresh),
            }
            for label, mask in quadrants.items():
                vmask = mask & valid
                tot = int(vmask.sum())
                n_s_ = int((suc[vmask] == 1).sum())
                n_f_ = int((suc[vmask] == 0).sum())
                sr_pct = 100.0 * n_s_ / tot if tot > 0 else float("nan")
                emit(f"  {label:<38}  {tot:>6}  {n_s_:>8}  {n_f_:>8}  {sr_pct:>5.1f}%")

            # Spearman on combined min(enc, pred) score
            combined = np.minimum(enc_mean, pred_mean)
            rho_c, p_c = _spearman(combined[valid], suc[valid])
            fail_lbl = (suc[valid] == 0).astype(int)
            vals = -combined[valid]
            valid_v = ~np.isnan(vals)
            auc_c = float("nan")
            if valid_v.sum() >= 2 and len(np.unique(fail_lbl[valid_v])) == 2:
                auc_c = float(roc_auc_score(fail_lbl[valid_v], vals[valid_v]))
            emit(f"\n  min(enc_L0_cos, pred_L0_cos): AUC={auc_c:.4f}  ρ={rho_c:+.4f}  p={p_c:.4f}")

            # Correlation between enc and pred scores
            both_valid = ~np.isnan(enc_mean) & ~np.isnan(pred_mean) & valid
            if both_valid.sum() >= 3:
                r_ep, p_ep = stats.pearsonr(enc_mean[both_valid], pred_mean[both_valid])
                emit(f"  Pearson r(enc_L0_cos, pred_L0_cos) = {r_ep:.4f}  p={p_ep:.4f}")

            # --- Mixed K/B quadrant: fd5 (knowledge) × pred_L0_cos (behavior) ---
            # Find the best single-layer fd5 AUC to use as knowledge proxy
            best_fd5_layer, best_fd5_arr = 0, None
            best_fd5_auc = 0.0
            for l in range(n_el):
                fd5_arr_l = arrs.get(f"activation_goal_code_cos_L{l}")
                if fd5_arr_l is None:
                    continue
                fd5_mean_l = np.nanmean(fd5_arr_l, axis=1)
                fl = (suc[valid] == 0).astype(int)
                vl = ~np.isnan(fd5_mean_l[valid])
                if vl.sum() >= 2 and len(np.unique(fl[vl])) == 2:
                    try:
                        auc_l = float(roc_auc_score(fl[vl], fd5_mean_l[valid][vl]))
                        if auc_l > best_fd5_auc:
                            best_fd5_auc, best_fd5_layer, best_fd5_arr = auc_l, l, fd5_arr_l
                    except Exception:
                        pass
            if best_fd5_arr is not None:
                fd5_mean = np.nanmean(best_fd5_arr, axis=1)
                fd5_thresh = float(np.nanmedian(fd5_mean))
                emit(f"\n  Mixed K/B quadrant (enc=fd5_L{best_fd5_layer} [knowledge], pred=pred_L0_cos [behavior]):")
                emit(f"  enc threshold (fd5 median)={fd5_thresh:.4f}  pred threshold={pred_thresh:.4f}")
                emit(f"\n  {'Quadrant':<40}  {'Total':>6}  {'Success':>8}  {'Failure':>8}  {'SR%':>6}")
                kb_quadrants = {
                    "knowledge_high / behavior_high (healthy)":     (fd5_mean >= fd5_thresh) & (pred_mean >= pred_thresh),
                    "knowledge_high / behavior_low  (plan fail)":   (fd5_mean >= fd5_thresh) & (pred_mean < pred_thresh),
                    "knowledge_low  / behavior_high (percep fail)": (fd5_mean < fd5_thresh)  & (pred_mean >= pred_thresh),
                    "knowledge_low  / behavior_low  (compound)":    (fd5_mean < fd5_thresh)  & (pred_mean < pred_thresh),
                }
                for label, mask in kb_quadrants.items():
                    vmask = mask & valid
                    tot = int(vmask.sum())
                    n_s_ = int((suc[vmask] == 1).sum())
                    n_f_ = int((suc[vmask] == 0).sum())
                    sr_pct = 100.0 * n_s_ / tot if tot > 0 else float("nan")
                    emit(f"  {label:<40}  {tot:>6}  {n_s_:>8}  {n_f_:>8}  {sr_pct:>5.1f}%")

            # --- Pure activation quadrant: fd5 (knowledge) × emb_cost (behavior) ---
            # Uses activation-based proxies for both axes to contrast with the centroid quadrant.
            # Knowledge axis: best-layer activation_goal_code_cos (fd5) — how well the encoder
            #   activation code matches the goal in feature space.
            # Behavior axis: -emb_cost_best — how close the best plan's endpoint embedding is to
            #   the goal embedding (inverted so higher = better alignment).
            emb_cost_arr = arrs.get("emb_cost_best")
            best_act_layer, best_act_arr = 0, None
            best_act_auc = 0.0
            for l in range(n_el):
                act_arr_l = arrs.get(f"activation_goal_code_cos_L{l}")
                if act_arr_l is None:
                    continue
                act_mean_l = np.nanmean(act_arr_l, axis=1)
                fl = (suc[valid] == 0).astype(int)
                vl = ~np.isnan(act_mean_l[valid])
                if vl.sum() >= 2 and len(np.unique(fl[vl])) == 2:
                    try:
                        auc_l = float(roc_auc_score(fl[vl], -act_mean_l[valid][vl]))
                        if auc_l > best_act_auc:
                            best_act_auc, best_act_layer, best_act_arr = auc_l, l, act_arr_l
                    except Exception:
                        pass

            if best_act_arr is not None and emb_cost_arr is not None:
                act_know_mean = np.nanmean(best_act_arr, axis=1)
                emb_cost_mean = np.nanmean(emb_cost_arr, axis=1)
                act_behav_mean = -emb_cost_mean  # higher = closer to goal = more aligned

                act_know_thresh = float(np.nanmedian(act_know_mean))
                act_behav_thresh = float(np.nanmedian(act_behav_mean))

                emit(f"\n  Pure activation quadrant "
                     f"(knowledge=act_fd5_L{best_act_layer}, behavior=1-emb_cost):")
                emit(f"  knowledge threshold={act_know_thresh:.4f}  "
                     f"behavior threshold={act_behav_thresh:.5f}")
                emit(f"\n  {'Quadrant':<40}  {'Total':>6}  {'Success':>8}  {'Failure':>8}  {'SR%':>6}")
                act_quadrants = {
                    "act_know_high / act_behav_high (healthy)":     (act_know_mean >= act_know_thresh) & (act_behav_mean >= act_behav_thresh),
                    "act_know_high / act_behav_low  (plan fail)":   (act_know_mean >= act_know_thresh) & (act_behav_mean < act_behav_thresh),
                    "act_know_low  / act_behav_high (percep fail)": (act_know_mean < act_know_thresh)  & (act_behav_mean >= act_behav_thresh),
                    "act_know_low  / act_behav_low  (compound)":    (act_know_mean < act_know_thresh)  & (act_behav_mean < act_behav_thresh),
                }
                for label, mask in act_quadrants.items():
                    vmask = mask & valid
                    tot = int(vmask.sum())
                    n_s_ = int((suc[vmask] == 1).sum())
                    n_f_ = int((suc[vmask] == 0).sum())
                    sr_pct = 100.0 * n_s_ / tot if tot > 0 else float("nan")
                    emit(f"  {label:<40}  {tot:>6}  {n_s_:>8}  {n_f_:>8}  {sr_pct:>5.1f}%")

                both_valid = ~np.isnan(act_know_mean) & ~np.isnan(act_behav_mean) & valid
                if both_valid.sum() >= 3:
                    r_aa, p_aa = stats.pearsonr(act_know_mean[both_valid], act_behav_mean[both_valid])
                    emit(f"\n  Pearson r(act_knowledge, act_behavior) = {r_aa:.4f}  p={p_aa:.4f}")
            elif best_act_arr is None:
                emit("\n  Pure activation quadrant: no activation_goal_code_cos data available.")
    else:
        emit("  Insufficient data (need both encoder and predictor centroids).")

    # ------------------------------------------------------------------
    # E3: rollout centroid total variation
    # ------------------------------------------------------------------
    emit("\n--- E3: Rollout centroid total variation ---")
    for label, key in [
        ("rollout_tv_l2 (L2 TV, normalised)", "rollout_tv_l2"),
        ("rollout_tv_cos (cos TV, normalised)", "rollout_tv_cos"),
        ("rollout_end_start_cos (↑ = coherent)", "rollout_end_start_cos"),
    ]:
        arr = arrs.get(key)
        if arr is None or np.all(np.isnan(arr)):
            emit(f"  {label}: no data")
            continue
        mean_v = np.nanmean(arr, axis=1)
        fail_lbl = (suc[valid] == 0).astype(int)
        # TV is high for failures; end_start_cos is high for successes
        if "end_start" in key:
            vals = -mean_v[valid]   # invert so higher = more failure
        else:
            vals = mean_v[valid]
        valid_v = ~np.isnan(vals)
        auc = float("nan")
        if valid_v.sum() >= 2 and len(np.unique(fail_lbl[valid_v])) == 2:
            auc = float(roc_auc_score(fail_lbl[valid_v], vals[valid_v]))
        rho, p = _spearman(mean_v[valid], suc[valid])
        ms = float(np.nanmean(arr[suc == 1]))
        mf = float(np.nanmean(arr[suc == 0]))
        emit(f"  {label:<42}  AUC={auc:.4f}  ρ={rho:+.4f}  p={p:.4f}"
             f"  Mean(S)={ms:.4f}  Mean(F)={mf:.4f}")

    # Per-step rollout TV
    if "rollout_tv_l2" in arrs:
        emit(f"\n  Per-step rollout_tv_l2  success vs fail:")
        emit(f"  {'Step':>4}  {'Mean(S)':>10}  {'Mean(F)':>10}  {'t':>8}  {'p':>8}")
        for t in range(max_s):
            r = _step_stats(arrs["rollout_tv_l2"], suc, t)
            emit(f"  {t:>4}  {r['mean_success']:>10.5f}  {r['mean_fail']:>10.5f}"
                 f"  {r['t']:>8.3f}  {r['p']:>8.4f}")

    # ------------------------------------------------------------------
    # E4: action centroid norm
    # ------------------------------------------------------------------
    emit("\n--- E4: Action centroid norm ---")
    arr = arrs.get("action_centroid_norm")
    if arr is None or np.all(np.isnan(arr)):
        emit("  No data.")
    else:
        mean_v = np.nanmean(arr, axis=1)
        fail_lbl = (suc[valid] == 0).astype(int)
        # Low norm = action-insensitive = may indicate failure
        vals = -mean_v[valid]
        valid_v = ~np.isnan(vals)
        auc = float("nan")
        if valid_v.sum() >= 2 and len(np.unique(fail_lbl[valid_v])) == 2:
            auc = float(roc_auc_score(fail_lbl[valid_v], vals[valid_v]))
        rho, p = _spearman(mean_v[valid], suc[valid])
        ms = float(np.nanmean(arr[suc == 1]))
        mf = float(np.nanmean(arr[suc == 0]))
        emit(f"  action_centroid_norm  AUC(low→fail)={auc:.4f}  ρ={rho:+.4f}  p={p:.4f}"
             f"  Mean(S)={ms:.5f}  Mean(F)={mf:.5f}")

        emit(f"\n  Per-step action_centroid_norm  success vs fail:")
        emit(f"  {'Step':>4}  {'Mean(S)':>12}  {'Mean(F)':>12}  {'t':>8}  {'p':>8}")
        for t in range(max_s):
            r = _step_stats(arr, suc, t)
            emit(f"  {t:>4}  {r['mean_success']:>12.5f}  {r['mean_fail']:>12.5f}"
                 f"  {r['t']:>8.3f}  {r['p']:>8.4f}")

    # ------------------------------------------------------------------
    # E5: calibration cos (prev pred centroid vs current obs centroid)
    # ------------------------------------------------------------------
    emit("\n--- E5: Post-execution calibration cos ---")
    emit("  (cos between current obs centroid and previous step's predicted centroid)")
    emit("  NaN at step 0 is expected — no prior prediction available.")
    if n_cl == 0:
        emit("  No calibration data collected.")
    else:
        emit(f"\n  {'Layer':>6}  {'AUC(↓cos→fail)':>15}  {'ρ':>8}  {'p':>8}  "
             f"{'Mean(S)':>9}  {'Mean(F)':>9}")
        best_calib_auc, best_calib_layer = 0.0, -1
        for l in range(n_cl):
            arr = arrs.get(f"calib_L{l}_cos")
            if arr is None:
                continue
            mean_v = np.nanmean(arr, axis=1)
            fail_lbl = (suc[valid] == 0).astype(int)
            vals = -mean_v[valid]   # low cos = mismatch = bad
            valid_v = ~np.isnan(vals)
            auc = float("nan")
            if valid_v.sum() >= 2 and len(np.unique(fail_lbl[valid_v])) == 2:
                auc = float(roc_auc_score(fail_lbl[valid_v], vals[valid_v]))
            rho, p = _spearman(mean_v[valid], suc[valid])
            ms = float(np.nanmean(arr[suc == 1]))
            mf = float(np.nanmean(arr[suc == 0]))
            emit(f"  L{l:<5}  {auc:>15.4f}  {rho:>8.4f}  {p:>8.4f}  "
                 f"{ms:>9.4f}  {mf:>9.4f}")
            if not np.isnan(auc) and auc > best_calib_auc:
                best_calib_auc = auc
                best_calib_layer = l
        if best_calib_layer >= 0:
            emit(f"\n  Best calibration layer: L{best_calib_layer} (AUC={best_calib_auc:.4f})")

        # Per-step calibration
        if n_cl > 0:
            arr0 = arrs.get("calib_L0_cos")
            if arr0 is not None:
                emit(f"\n  Per-step calib_L0_cos  success vs fail:")
                emit(f"  {'Step':>4}  {'Mean(S)':>10}  {'Mean(F)':>10}  {'t':>8}  {'p':>8}")
                for t in range(max_s):
                    r = _step_stats(arr0, suc, t)
                    emit(f"  {t:>4}  {r['mean_success']:>10.4f}  {r['mean_fail']:>10.4f}"
                         f"  {r['t']:>8.3f}  {r['p']:>8.4f}")

    # ------------------------------------------------------------------
    # E5b: Activation-based calibration (analogue of E5 using embeddings)
    # ------------------------------------------------------------------
    emit("\n--- E5b: Activation-based calibration cos (embedding analogue) ---")
    act_arr = arrs.get("calib_act_cos")
    if act_arr is None or np.all(np.isnan(act_arr)):
        emit("  No activation calibration data (re-run eval with updated code).")
    else:
        act_mean = np.nanmean(act_arr, axis=1)
        fail_lbl_act = (suc[valid] == 0).astype(int)
        vals_act = -act_mean[valid]
        valid_v_act = ~np.isnan(vals_act)
        auc_act = float("nan")
        if valid_v_act.sum() >= 2 and len(np.unique(fail_lbl_act[valid_v_act])) == 2:
            auc_act = float(roc_auc_score(fail_lbl_act[valid_v_act], vals_act[valid_v_act]))
        rho_act, p_act = _spearman(act_mean[valid], suc[valid])
        emit(f"  calib_act_cos (embedding analogue)  AUC={auc_act:.4f}  ρ={rho_act:+.4f}  p={p_act:.4f}")
        # Compare with centroid calib
        c0_arr = arrs.get("calib_L0_cos")
        if c0_arr is not None:
            c0_mean = np.nanmean(c0_arr, axis=1)
            both = ~np.isnan(c0_mean) & ~np.isnan(act_mean) & valid
            if both.sum() >= 3:
                from scipy import stats as _s
                r_ca, p_ca = _s.pearsonr(c0_mean[both], act_mean[both])
                emit(f"  Pearson r(calib_L0_cos, calib_act_cos) = {r_ca:.4f}  p={p_ca:.4f}")
                # Direct AUC comparison
                vals_c0 = -c0_mean[valid]
                vc0 = ~np.isnan(vals_c0)
                auc_c0 = float("nan")
                if vc0.sum() >= 2 and len(np.unique(fail_lbl_act[vc0])) == 2:
                    auc_c0 = float(roc_auc_score(fail_lbl_act[vc0], vals_c0[vc0]))
                emit(f"  Direct comparison:  calib_L0 AUC={auc_c0:.4f}  calib_act AUC={auc_act:.4f}  Δ={auc_c0-auc_act:+.4f}")

    emit("\n" + "=" * 70)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Boilerplate (copied from eval_planning_diagnostic.py)
# ---------------------------------------------------------------------------

def _resolve_ckpt_local(policy_name: str) -> Path:
    return _resolve_ckpt(policy_name)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="./config/eval", config_name="pusht")
def run(cfg: DictConfig):
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget
    ), "horizon × action_block must be <= eval_budget"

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
        model = ExtendedDiagnosticJEPA(
            jepa,
            cem_n_steps=cem_n_steps,
            receding_steps_per_ep=receding_steps_per_ep,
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

    stablewm_home = os.environ.get("STABLEWM_HOME", "")
    results_path = (
        Path(stablewm_home) if stablewm_home else Path(swm.data.utils.get_cache_dir())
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
        analysis_text = analyse_extended(model._log, episode_successes)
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
            f.write("\n==== NEW EXPERIMENTS ANALYSIS ====\n")
            f.write(analysis_text)
            f.write("\n")
    print(f"Results written to {out_path}")


if __name__ == "__main__":
    run()
