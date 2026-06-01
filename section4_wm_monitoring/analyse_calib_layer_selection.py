"""
analyse_calib_layer_selection.py

Explores three layer-agnostic alternatives to oracle layer selection for c_calib:

  Option 1 — Small-buffer cross-validation:
    Simulate a practitioner who has n_labeled episodes with outcome labels.
    Pick the best calib layer by held-out AUC on that buffer, evaluate on remainder.
    Reports: recovery rate of the true best layer, mean AUC of selected vs oracle.

  Option 2 — Multi-layer logistic probe across all calib layers:
    Logistic regression on all 6 calib_L{k} mean values, k-fold CV.
    Direct comparison to best single layer and mean-layer baseline.

  Option 3 — Fixed heuristics (last layer, mean across layers):
    Last layer = L5 (deepest predictor MLP). Mean = average of L0–L5.

Seeds used: 40, 41, 43, 44 (from ood_act files) for both tasks.
Seed 42 log.json is corrupted; excluded from per-episode analysis.
"""

import json
import os
import numpy as np
from pathlib import Path
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, LeaveOneOut

os.environ.setdefault("STABLEWM_HOME", str(Path.home() / ".stable-wm"))
_BASE = Path(os.environ["STABLEWM_HOME"])

N_CALIB_LAYERS = 6
SEEDS = [40, 41, 43, 44]
N_CV_REPS = 200  # repetitions for small-buffer simulation


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_log(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Returns (calib_means, successes) where:
      calib_means : (n_ep, n_layers)  — mean calib_cos per episode per layer
      successes   : (n_ep,)           — 1/0
    """
    if not path.exists():
        return None
    with path.open() as f:
        d = json.load(f)
    log = d["log"]
    ep_successes = d["episode_successes"]

    # Group by fingerprint
    seen: dict[str, int] = {}
    ep_steps: dict[int, list] = defaultdict(list)
    for e in log:
        fp = e["fingerprint"]
        if fp not in seen:
            seen[fp] = len(seen)
        ep_steps[seen[fp]].append(e)

    n_ep = len(seen)
    calib = np.full((n_ep, N_CALIB_LAYERS), np.nan)
    for ep_idx, steps in ep_steps.items():
        for e in steps:
            vals = e.get("calibration_cos", [])
            for l, v in enumerate(vals):
                if not (isinstance(v, float) and v != v):  # skip nan
                    if np.isnan(calib[ep_idx, l]):
                        calib[ep_idx, l] = v
                    else:
                        calib[ep_idx, l] = (calib[ep_idx, l] + v) / 2  # running mean

    suc = np.array(ep_successes[:n_ep], dtype=float)
    return calib, suc


def load_all(task: str) -> tuple[np.ndarray, np.ndarray]:
    """Pool all valid seeds for a task."""
    calib_list, suc_list = [], []
    for seed in SEEDS:
        path = _BASE / task / "gap_exp" / f"ood_act_s{seed}.log.json"
        result = load_log(path)
        if result is None:
            print(f"  {task} seed {seed}: missing")
            continue
        c, s = result
        # Drop episodes with all-nan calib
        valid = ~np.all(np.isnan(c), axis=1)
        calib_list.append(c[valid])
        suc_list.append(s[valid])
    return np.vstack(calib_list), np.concatenate(suc_list)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def layer_aucs(calib: np.ndarray, suc: np.ndarray) -> np.ndarray:
    """AUC for each layer (higher calib = more likely success → flip for failure AUC)."""
    fail = (suc == 0).astype(int)
    aucs = np.full(N_CALIB_LAYERS, np.nan)
    for l in range(N_CALIB_LAYERS):
        vals = calib[:, l]
        valid = ~np.isnan(vals)
        if valid.sum() < 10 or len(np.unique(fail[valid])) < 2:
            continue
        aucs[l] = roc_auc_score(fail[valid], -vals[valid])
    return aucs


def probe_auc_cv(calib: np.ndarray, suc: np.ndarray, k: int = 5) -> float:
    """k-fold cross-validated AUC of logistic probe on all calib layers."""
    fail = (suc == 0).astype(int)
    valid = ~np.any(np.isnan(calib), axis=1)
    X, y = calib[valid], fail[valid]
    if len(np.unique(y)) < 2 or y.sum() < 3:
        return float("nan")
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
    preds = np.full(len(y), np.nan)
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(X[tr], y[tr])
        preds[te] = clf.predict_proba(X[te])[:, 1]
    valid2 = ~np.isnan(preds)
    if len(np.unique(y[valid2])) < 2:
        return float("nan")
    return float(roc_auc_score(y[valid2], preds[valid2]))


def mean_layer_auc(calib: np.ndarray, suc: np.ndarray) -> float:
    fail = (suc == 0).astype(int)
    mean_c = np.nanmean(calib, axis=1)
    valid = ~np.isnan(mean_c)
    if valid.sum() < 10 or len(np.unique(fail[valid])) < 2:
        return float("nan")
    return float(roc_auc_score(fail[valid], -mean_c[valid]))


def fixed_layer_auc(calib: np.ndarray, suc: np.ndarray, layer: int) -> float:
    fail = (suc == 0).astype(int)
    vals = calib[:, layer]
    valid = ~np.isnan(vals)
    if valid.sum() < 10 or len(np.unique(fail[valid])) < 2:
        return float("nan")
    return float(roc_auc_score(fail[valid], -vals[valid]))


# ---------------------------------------------------------------------------
# Option 1: Small-buffer CV layer selection
# ---------------------------------------------------------------------------

def simulate_cv_selection(calib: np.ndarray, suc: np.ndarray,
                          n_labeled: int, n_reps: int = N_CV_REPS) -> dict:
    """
    Repeatedly:
      1. Sample n_labeled episodes as the selection buffer.
      2. Pick the layer with highest LOO-CV AUC on the buffer.
      3. Evaluate that layer's AUC on the held-out remainder.
    Returns mean/std of selected AUC, recovery rate, and oracle AUC.
    """
    fail = (suc == 0).astype(int)
    valid = ~np.any(np.isnan(calib), axis=1) & ~np.isnan(suc)
    calib_v, fail_v = calib[valid], fail[valid]
    n = len(fail_v)
    if n < n_labeled + 10:
        return {}

    true_best = int(np.nanargmax(layer_aucs(calib_v, fail_v)))
    oracle_auc = float(roc_auc_score(fail_v, -calib_v[:, true_best]))

    selected_aucs, recovered = [], []
    rng = np.random.default_rng(0)
    for _ in range(n_reps):
        idx = rng.choice(n, size=n_labeled, replace=False)
        rest = np.setdiff1d(np.arange(n), idx)
        if len(np.unique(fail_v[rest])) < 2:
            continue
        # Select layer: LOO-CV on buffer (if enough failures), else best by AUC
        buf_aucs = []
        for l in range(N_CALIB_LAYERS):
            buf_f = fail_v[idx]
            buf_c = calib_v[idx, l]
            if len(np.unique(buf_f)) < 2:
                buf_aucs.append(0.5)
                continue
            try:
                a = roc_auc_score(buf_f, -buf_c)
            except Exception:
                a = 0.5
            buf_aucs.append(a)
        chosen = int(np.argmax(buf_aucs))
        # Evaluate on remainder
        eval_auc = roc_auc_score(fail_v[rest], -calib_v[rest, chosen])
        selected_aucs.append(eval_auc)
        recovered.append(chosen == true_best)

    return {
        "oracle_auc": oracle_auc,
        "true_best_layer": true_best,
        "mean_selected_auc": float(np.mean(selected_aucs)) if selected_aucs else float("nan"),
        "std_selected_auc": float(np.std(selected_aucs)) if selected_aucs else float("nan"),
        "recovery_rate": float(np.mean(recovered)) if recovered else float("nan"),
        "n_reps": len(selected_aucs),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def analyse_task(task: str, label: str) -> None:
    print(f"\n{'='*65}")
    print(f"{label} OOD — c_calib layer selection analysis (seeds {SEEDS})")
    print(f"{'='*65}")

    calib, suc = load_all(task)
    n_ep = len(suc)
    n_fail = int((suc == 0).sum())
    print(f"  Episodes: {n_ep}  failures: {n_fail}  SR: {100*(suc==1).mean():.1f}%")

    # Per-layer AUCs
    aucs = layer_aucs(calib, suc)
    best_layer = int(np.nanargmax(aucs))
    print(f"\n  Per-layer AUC:")
    for l, a in enumerate(aucs):
        marker = " ← best" if l == best_layer else ""
        print(f"    L{l}: {a:.4f}{marker}")

    # Option 3: fixed heuristics
    auc_last = fixed_layer_auc(calib, suc, N_CALIB_LAYERS - 1)
    auc_mean = mean_layer_auc(calib, suc)
    auc_L0   = fixed_layer_auc(calib, suc, 0)
    print(f"\n  Option 3 — Fixed heuristics:")
    print(f"    Last layer (L{N_CALIB_LAYERS-1}): AUC = {auc_last:.4f}")
    print(f"    Mean across layers:    AUC = {auc_mean:.4f}")
    print(f"    L0 (shallowest):       AUC = {auc_L0:.4f}")
    print(f"    Oracle best (L{best_layer}):      AUC = {aucs[best_layer]:.4f}")

    # Option 2: multi-layer probe
    auc_probe = probe_auc_cv(calib, suc)
    print(f"\n  Option 2 — Multi-layer probe (6-fold CV): AUC = {auc_probe:.4f}")
    print(f"    Δ vs oracle best: {auc_probe - aucs[best_layer]:+.4f}")
    print(f"    Δ vs mean layer:  {auc_probe - auc_mean:+.4f}")

    # Option 1: small-buffer CV selection
    print(f"\n  Option 1 — Small-buffer CV layer selection:")
    print(f"    {'n_labeled':>10}  {'mean_AUC':>9}  {'±std':>7}  "
          f"{'recover%':>9}  {'Δ_oracle':>9}")
    for n_lab in [10, 20, 30, 50]:
        res = simulate_cv_selection(calib, suc, n_labeled=n_lab)
        if not res:
            continue
        print(f"    {n_lab:>10}  {res['mean_selected_auc']:>9.4f}  "
              f"{res['std_selected_auc']:>7.4f}  "
              f"{res['recovery_rate']*100:>8.1f}%  "
              f"{res['mean_selected_auc']-res['oracle_auc']:>+9.4f}")

    # Per-seed breakdown for reproducibility
    print(f"\n  Per-seed AUC (best / probe / mean / last):")
    for seed in SEEDS:
        path = _BASE / task / "gap_exp" / f"ood_act_s{seed}.log.json"
        res = load_log(path)
        if res is None:
            continue
        c, s = res
        valid = ~np.all(np.isnan(c), axis=1)
        c, s = c[valid], s[valid]
        sa = layer_aucs(c, s)
        bl = int(np.nanargmax(sa))
        print(f"    seed {seed}: best=L{bl}({sa[bl]:.4f})  "
              f"probe={probe_auc_cv(c, s):.4f}  "
              f"mean={mean_layer_auc(c, s):.4f}  "
              f"last={fixed_layer_auc(c, s, N_CALIB_LAYERS-1):.4f}")


if __name__ == "__main__":
    analyse_task("pusht",   "Push-T")
    analyse_task("tworoom", "TwoRoom")
