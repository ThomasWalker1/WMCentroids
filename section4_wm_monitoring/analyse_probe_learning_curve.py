"""analyse_probe_learning_curve.py  (W9)

Probe overfitting diagnostic: plots multi-layer logistic probe AUC vs the
number of evaluation episodes used to train/evaluate the probe via
leave-one-out or stratified k-fold cross-validation.

Addresses reviewer weakness W9: the multi-layer probe underperforms a single
centroid layer in-distribution.  If performance rises with n_episodes, the
underperformance is a label-scarcity problem (n=50 is too few to train 12
features).  If it plateaus below the single-signal AUC, there is a structural
reason (cross-layer collinearity or probe overfitting to within-distribution
variation).

Usage:
    python analyse_probe_learning_curve.py \
        --log  /path/to/indist_s42.log.json \
        --task pusht \
        [--ood-log /path/to/ood_clean_s42.log.json]

    The script also auto-discovers log files in $STABLEWM_HOME if --log is
    omitted.

Output:
    Console table + optional CSV written to the same directory as the log.
"""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, LeaveOneOut
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

os.environ.setdefault("STABLEWM_HOME", str(Path.home() / ".stable-wm"))
_BASE = Path(os.environ["STABLEWM_HOME"])


# ---------------------------------------------------------------------------
# Log loading
# ---------------------------------------------------------------------------

def load_log(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (X, y):
      X  shape (n_episodes, n_layers)  — per-episode mean fd4 goal-code cosine
                                         at each encoder layer.
      y  shape (n_episodes,)            — binary success label.

    The log is a flat list of per-step dicts keyed by 'fingerprint' (one
    fingerprint per episode).  Steps are grouped by fingerprint in insertion
    order.
    """
    with path.open() as f:
        data = json.load(f)

    successes_list = data["episode_successes"]
    log: list[dict] = data["log"]

    # Group log entries by fingerprint (preserving insertion order = episode order)
    from collections import OrderedDict
    ep_steps: "OrderedDict[str, list[dict]]" = OrderedDict()
    for entry in log:
        fp = entry["fingerprint"]
        if fp not in ep_steps:
            ep_steps[fp] = []
        ep_steps[fp].append(entry)

    fingerprints = list(ep_steps.keys())
    n_ep = len(fingerprints)

    # Map fingerprints to episode indices via successes list ordering
    # The successes list matches fingerprint order
    if len(successes_list) != n_ep:
        raise ValueError(
            f"Mismatch: {len(successes_list)} successes but {n_ep} fingerprints"
        )
    successes = np.array(successes_list, dtype=float)

    # Detect n_layers
    n_layers = None
    for fp in fingerprints:
        for step in ep_steps[fp]:
            v = step.get("centroid_goal_code_cos_per_layer")
            if v is not None:
                n_layers = len(v)
                break
        if n_layers is not None:
            break
    if n_layers is None:
        raise ValueError("No centroid_goal_code_cos_per_layer found in log.")

    X = np.full((n_ep, n_layers), np.nan)
    for ep_idx, fp in enumerate(fingerprints):
        layer_vals: list[list[float]] = [[] for _ in range(n_layers)]
        for step in ep_steps[fp]:
            v = step.get("centroid_goal_code_cos_per_layer")
            if v is not None:
                for l, val in enumerate(v):
                    if val is not None and not (isinstance(val, float) and np.isnan(val)):
                        layer_vals[l].append(float(val))
        for l in range(n_layers):
            if layer_vals[l]:
                X[ep_idx, l] = float(np.mean(layer_vals[l]))

    # Drop episodes where all layers are NaN
    valid = ~np.all(np.isnan(X), axis=1)
    X = X[valid]
    y = successes[valid]

    # Fill remaining NaNs with column medians
    for l in range(X.shape[1]):
        col = X[:, l]
        nan_mask = np.isnan(col)
        if nan_mask.any():
            col[nan_mask] = float(np.nanmedian(col))

    return X.astype(float), y.astype(float)


# ---------------------------------------------------------------------------
# Probe fitting
# ---------------------------------------------------------------------------

def probe_auc_cv(X: np.ndarray, y: np.ndarray,
                 n_splits: int = 5) -> tuple[float, float]:
    """
    Stratified k-fold cross-validated AUC for a logistic regression on X → y.
    Returns (mean_auc, std_auc).
    """
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    if len(y) <= n_splits:
        cv = LeaveOneOut()
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)

    aucs = []
    for train_idx, test_idx in cv.split(X, y):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
            continue
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)
        clf = LogisticRegression(max_iter=500, C=1.0, random_state=0)
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)[:, 1]
        aucs.append(roc_auc_score(y_te, proba))

    return (float(np.mean(aucs)), float(np.std(aucs))) if aucs else (float("nan"), float("nan"))


def single_layer_auc(x: np.ndarray, y: np.ndarray) -> float:
    """AUC for a single feature column (no probe needed)."""
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, x))


# ---------------------------------------------------------------------------
# Learning curve
# ---------------------------------------------------------------------------

def learning_curve(X: np.ndarray, y: np.ndarray,
                   n_sizes: int = 10,
                   n_repeats: int = 10,
                   n_splits: int = 5) -> list[dict]:
    """
    For each subset size (log-spaced from 10 to len(y)), repeatedly subsample
    and evaluate the probe via CV.  Returns list of dicts with keys:
      n, probe_auc_mean, probe_auc_std, best_layer_auc_mean, best_layer_auc_std
    """
    n_total = len(y)
    sizes = np.unique(np.round(
        np.geomspace(max(n_splits * 2, 10), n_total, n_sizes)
    ).astype(int))
    sizes = [s for s in sizes if s <= n_total]

    results = []
    for n in sizes:
        probe_aucs, layer_aucs = [], []
        for _ in range(n_repeats):
            # Stratified subsample
            pos_idx = np.where(y == 1)[0]
            neg_idx = np.where(y == 0)[0]
            n_pos = max(1, round(n * len(pos_idx) / n_total))
            n_neg = max(1, n - n_pos)
            n_pos = min(n_pos, len(pos_idx))
            n_neg = min(n_neg, len(neg_idx))
            rng = np.random.default_rng(seed=_)
            chosen = np.concatenate([
                rng.choice(pos_idx, n_pos, replace=False),
                rng.choice(neg_idx, n_neg, replace=False),
            ])
            Xs, ys = X[chosen], y[chosen]
            if len(np.unique(ys)) < 2:
                continue
            pa, _ = probe_auc_cv(Xs, ys, n_splits=min(n_splits, len(ys) // 2))
            # Best single layer
            la = max(single_layer_auc(Xs[:, l], ys) for l in range(Xs.shape[1]))
            probe_aucs.append(pa)
            layer_aucs.append(la)

        if probe_aucs:
            results.append({
                "n": int(n),
                "probe_auc_mean": float(np.mean(probe_aucs)),
                "probe_auc_std":  float(np.std(probe_aucs)),
                "best_layer_auc_mean": float(np.mean(layer_aucs)),
                "best_layer_auc_std":  float(np.std(layer_aucs)),
            })
    return results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def report(results: list[dict], task: str, regime: str) -> None:
    print(f"\n{'='*72}")
    print(f"PROBE LEARNING CURVE — {task.upper()} {regime.upper()}")
    print(f"{'='*72}")
    print(f"  {'n':>5}  {'Probe AUC':>12}  {'Best Layer AUC':>15}  {'Gap':>8}")
    print("  " + "-" * 50)
    for r in results:
        gap = r["probe_auc_mean"] - r["best_layer_auc_mean"]
        print(f"  {r['n']:>5}  "
              f"{r['probe_auc_mean']:.4f}±{r['probe_auc_std']:.4f}  "
              f"{r['best_layer_auc_mean']:.4f}±{r['best_layer_auc_std']:.4f}  "
              f"{gap:>+8.4f}")
    # Interpretation
    if results:
        first, last = results[0], results[-1]
        probe_gain = last["probe_auc_mean"] - first["probe_auc_mean"]
        layer_gain = last["best_layer_auc_mean"] - first["best_layer_auc_mean"]
        final_gap = last["probe_auc_mean"] - last["best_layer_auc_mean"]
        print(f"\n  Probe AUC gain from n={first['n']} to n={last['n']}: {probe_gain:+.4f}")
        print(f"  Best-layer AUC gain:                              {layer_gain:+.4f}")
        print(f"  Final probe−best-layer gap at n={last['n']}:         {final_gap:+.4f}")
        if probe_gain > 0.02:
            print("  INTERPRETATION: AUC rising with n → label-scarcity is the primary")
            print("    cause of the in-distribution underperformance.")
        elif final_gap < -0.02:
            print("  INTERPRETATION: Probe plateaus below best single layer →")
            print("    structural reason (collinearity, overfitting to noise).")
        else:
            print("  INTERPRETATION: Probe ≈ best single layer at full n →")
            print("    no benefit from multi-layer aggregation in-distribution.")


def save_csv(results: list[dict], path: Path) -> None:
    lines = ["n,probe_auc_mean,probe_auc_std,best_layer_auc_mean,best_layer_auc_std"]
    for r in results:
        lines.append(
            f"{r['n']},{r['probe_auc_mean']:.6f},{r['probe_auc_std']:.6f},"
            f"{r['best_layer_auc_mean']:.6f},{r['best_layer_auc_std']:.6f}"
        )
    path.write_text("\n".join(lines) + "\n")
    print(f"  CSV written to {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _discover_log(task: str, regime: str) -> Path | None:
    base = _BASE / task / "gap_exp"
    if regime == "indist":
        for seed in [42, 40, 41, 43, 44]:
            p = base / f"indist_s{seed}_v2.log.json"
            if p.exists() and p.stat().st_size > 100:
                return p
        # Also check original filenames
        for seed in [42, 40, 41, 43, 44]:
            p = base / f"indist_s{seed}.log.json"
            if p.exists() and p.stat().st_size > 100:
                return p
    elif regime == "ood":
        for seed in [42, 40, 41, 43, 44]:
            p = base / f"ood_clean_s{seed}.log.json"
            if p.exists() and p.stat().st_size > 100:
                return p
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", type=Path, default=None,
                        help="Path to a .log.json file (auto-discovered if omitted)")
    parser.add_argument("--ood-log", type=Path, default=None,
                        help="Optional OOD log for comparison")
    parser.add_argument("--task", default="pusht", choices=["pusht", "tworoom"],
                        help="Task name (used for auto-discovery and labelling)")
    parser.add_argument("--n-sizes", type=int, default=10,
                        help="Number of sample-size points on the learning curve")
    parser.add_argument("--n-repeats", type=int, default=20,
                        help="Subsampling repeats per size")
    parser.add_argument("--save-csv", action="store_true",
                        help="Write learning-curve values to CSV alongside the log")
    args = parser.parse_args()

    logs_to_run: list[tuple[Path, str, str]] = []

    if args.log is not None:
        logs_to_run.append((args.log, args.task, "user-specified"))
    else:
        p = _discover_log(args.task, "indist")
        if p:
            logs_to_run.append((p, args.task, "indist"))
            print(f"Auto-discovered in-dist log: {p}")
        else:
            print(f"No in-dist log found for {args.task}.  "
                  "Re-run evaluations with run_indist_rerun.sh first.")

    if args.ood_log is not None:
        logs_to_run.append((args.ood_log, args.task, "ood"))

    if not logs_to_run:
        print("Nothing to analyse.  Exiting.")
        return

    for log_path, task, regime in logs_to_run:
        print(f"\nLoading {log_path} ...")
        try:
            X, y = load_log(log_path)
        except Exception as e:
            print(f"  ERROR loading log: {e}")
            continue
        n_ep, n_layers = X.shape
        n_pos = int(y.sum())
        print(f"  {n_ep} episodes  ({n_pos} successes, {n_ep-n_pos} failures)")
        print(f"  {n_layers} centroid layers")

        # Baseline: best single-layer AUC at full n
        best_l, best_auc = max(
            ((l, single_layer_auc(X[:, l], y)) for l in range(n_layers)),
            key=lambda t: t[1]
        )
        full_probe_auc, full_probe_std = probe_auc_cv(X, y)
        print(f"\n  Full-data results:")
        print(f"    Best single layer: L{best_l}  AUC={best_auc:.4f}")
        print(f"    All-layer probe CV AUC={full_probe_auc:.4f} ± {full_probe_std:.4f}")
        print(f"    Gap (probe − best layer): {full_probe_auc-best_auc:+.4f}")

        results = learning_curve(X, y, n_sizes=args.n_sizes, n_repeats=args.n_repeats)
        report(results, task, regime)

        if args.save_csv:
            csv_path = log_path.with_name(
                log_path.stem + f"_probe_learning_curve.csv"
            )
            save_csv(results, csv_path)


if __name__ == "__main__":
    main()
