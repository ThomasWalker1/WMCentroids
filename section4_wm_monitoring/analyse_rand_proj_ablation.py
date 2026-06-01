"""analyse_rand_proj_ablation.py  (W2)

Compares failure-prediction AUC for true LCH centroids vs random Gaussian
projections of the same MLP-block inputs across five OOD seeds.

If centroid AUC >> RP AUC, the Jacobian row-sum structure (Linear Centroids
Hypothesis) is the load-bearing signal.  If they are similar, any fixed linear
projection of the input embedding carries equivalent failure-predictive power.

Usage:
    python analyse_rand_proj_ablation.py

All result files are read from $STABLEWM_HOME/{pusht,tworoom}/gap_exp/.
True centroid files: ood_clean_s{40-44}.txt
Random-projection files: ood_rp_s{40-44}.txt
"""

import os
import re
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

os.environ.setdefault("STABLEWM_HOME", str(Path.home() / ".stable-wm"))
_BASE = Path(os.environ["STABLEWM_HOME"])

SEEDS = [40, 41, 42, 43, 44]

# Metrics to compare (label, regex pattern to extract AUC)
_METRICS = [
    ("fd4_mean",     r"centroid_goal_code_cos \(FD4\).*?AUC=([0-9.]+)"),
    ("fd4_best",     r"Best.*?centroid.*?AUC=([0-9.]+)"),
    ("calib_best",   r"Best calibration layer: L\d+ \(AUC=([0-9.]+)\)"),
    ("calib_L0",     r"calib_L0_cos.*?AUC=([0-9.]+)"),
    ("multilayer",   r"All-layer probe CV AUC=([0-9.]+)"),
    ("emb_cost",     r"emb_cost.*?AUC=([0-9.]+)"),
    ("fd5_mean",     r"activation_goal_code_cos \(FD5\).*?AUC=([0-9.]+)"),
]


def _parse(txt: str, pattern: str) -> float | None:
    m = re.search(pattern, txt)
    return float(m.group(1)) if m else None


def _read(path: Path) -> str | None:
    return path.read_text() if path.exists() else None


def _agg(vals: list) -> tuple[float, float]:
    v = [x for x in vals if x is not None and not np.isnan(x)]
    if not v:
        return float("nan"), float("nan")
    return float(np.mean(v)), float(np.std(v))


def analyse_task(task: str) -> None:
    gap = _BASE / task / "gap_exp"
    print(f"\n{'='*72}")
    print(f"W2 ABLATION: {task.upper()}  (centroid vs random projection, OOD, 5 seeds)")
    print(f"{'='*72}")

    results: dict[str, dict[str, list]] = {
        name: {"centroid": [], "rp": []} for name, _ in _METRICS
    }

    for seed in SEEDS:
        cent_txt = _read(gap / f"ood_clean_s{seed}.txt")
        rp_txt   = _read(gap / f"ood_rp_s{seed}.txt")

        if cent_txt is None:
            print(f"  MISSING: ood_clean_s{seed}.txt")
            continue
        if rp_txt is None:
            print(f"  MISSING: ood_rp_s{seed}.txt  (run run_rand_proj_ablation.sh first)")
            continue

        for name, pat in _METRICS:
            c = _parse(cent_txt, pat)
            r = _parse(rp_txt,   pat)
            results[name]["centroid"].append(c)
            results[name]["rp"].append(r)

    # --- Summary table ---
    print(f"\n  {'Signal':<18}  {'Centroid AUC':>14}  {'RP AUC':>14}  {'Δ':>8}  {'p':>7}")
    print(f"  {'-'*67}")
    for name, _ in _METRICS:
        c_vals = results[name]["centroid"]
        r_vals = results[name]["rp"]
        c_m, c_s = _agg(c_vals)
        r_m, r_s = _agg(r_vals)
        delta = c_m - r_m

        # Paired t-test where both are available
        pairs = [(c, r) for c, r in zip(c_vals, r_vals)
                 if c is not None and r is not None
                 and not np.isnan(c) and not np.isnan(r)]
        if len(pairs) >= 3:
            c_p, r_p = zip(*pairs)
            _, pval = scipy_stats.ttest_rel(c_p, r_p)
            p_str = f"{pval:.3f}"
            sig = "**" if pval < 0.01 else ("*" if pval < 0.05 else "  ")
        else:
            p_str = "  n/a"
            sig = "  "

        print(f"  {name:<18}  {c_m:>7.4f}±{c_s:.4f}  {r_m:>7.4f}±{r_s:.4f}  "
              f"{delta:>+8.4f}  {p_str:>7} {sig}")

    # --- Per-seed detail for fd4_mean (the key claim) ---
    print(f"\n  Per-seed detail for fd4_mean (primary Table 1 signal):")
    print(f"  {'Seed':>6}  {'Centroid':>10}  {'RP':>10}  {'Δ':>8}")
    for seed, c, r in zip(
        SEEDS,
        results["fd4_mean"]["centroid"],
        results["fd4_mean"]["rp"],
    ):
        if c is None or r is None:
            print(f"  {seed:>6}  {'?':>10}  {'?':>10}  {'?':>8}")
        else:
            print(f"  {seed:>6}  {c:>10.4f}  {r:>10.4f}  {c-r:>+8.4f}")

    # --- Interpretation ---
    c_m_fd4, c_s_fd4 = _agg(results["fd4_mean"]["centroid"])
    r_m_fd4, r_s_fd4 = _agg(results["fd4_mean"]["rp"])
    delta_fd4 = c_m_fd4 - r_m_fd4

    print(f"\n  Interpretation (fd4_mean, Δ = centroid − RP):")
    if np.isnan(delta_fd4):
        print("  Insufficient data to interpret.")
    elif delta_fd4 > 0.02:
        print(f"  Δ = {delta_fd4:+.4f}  → centroid OUTPERFORMS random projection.")
        print(f"  The Jacobian row-sum structure is load-bearing: structured")
        print(f"  sensitivity captures failure signal that random projections miss.")
    elif delta_fd4 < -0.02:
        print(f"  Δ = {delta_fd4:+.4f}  → random projection OUTPERFORMS centroid (unexpected).")
    else:
        print(f"  Δ = {delta_fd4:+.4f}  → centroid ≈ random projection (|Δ| < 0.02).")
        print(f"  The Jacobian structure adds marginal benefit; much of the signal")
        print(f"  is explained by the raw MLP-block input embedding alone.")


def main() -> None:
    for task in ["pusht", "tworoom"]:
        analyse_task(task)

    print(f"\n{'='*72}")
    print("Done.")


if __name__ == "__main__":
    main()
