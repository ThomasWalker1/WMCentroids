"""analyse_sae_results.py

Aggregate multi-seed SAE (fd6/fd7) results and compare against fd4/fd5.

Reads: {task}/gap_exp/{indist,ood}_sae_s{seed}.txt  (seeds 40-44)
Also reads the corresponding seed-42 file already computed:
  pusht/gap_exp/ood_sae_s42.txt, tworoom/gap_exp/ood_sae_s42.txt

Output: mean ± std across 5 seeds for fd4, fd5, fd6, fd7 under OOD and
in-distribution regimes, suitable for filling Table 1.
"""

import os
import re
import sys
from pathlib import Path

import numpy as np

STABLEWM_HOME = Path(os.environ.get("STABLEWM_HOME", str(Path.home() / ".stable-wm")))
SEEDS = [40, 41, 42, 43, 44]


def parse_auc(filepath: Path, signal_key: str) -> float | None:
    """Extract episode-level mean AUC for a given signal key from a result file."""
    if not filepath.exists():
        return None
    text = filepath.read_text()
    # Match lines like: "  sae_centroid_goal_code_cos (FD6)   AUC=0.9583  ..."
    # or: "  centroid_goal_code_cos (FD4)   AUC=0.9583  ..."
    pattern = re.compile(
        rf"{re.escape(signal_key)}.*?AUC=([0-9.]+)", re.IGNORECASE
    )
    m = pattern.search(text)
    if m:
        return float(m.group(1))
    return None


def collect_seeds(task: str, regime: str, seeds=SEEDS) -> dict[str, list[float]]:
    """Collect AUC values across seeds for fd4, fd5, fd6, fd7."""
    results: dict[str, list[float]] = {k: [] for k in ["fd4", "fd5", "fd6", "fd7", "emb_cost"]}

    prefix = "indist_sae_s" if regime == "indist" else "ood_sae_s"
    for seed in seeds:
        fpath = STABLEWM_HOME / task / "gap_exp" / f"{prefix}{seed}.txt"
        if regime == "ood" and seed == 42:
            # Seed 42 OOD was computed separately with the original filename
            alt = STABLEWM_HOME / task / "gap_exp" / f"ood_sae_s42.txt"
            fpath = alt if alt.exists() else fpath

        key_map = {
            "fd4": "centroid_goal_code_cos (FD4)",
            "fd5": "activation_goal_code_cos (FD5)",
            "fd6": "sae_centroid_goal_code_cos (FD6)",
            "fd7": "sae_activation_goal_code_cos (FD7)",
            "emb_cost": "emb_cost (1-cos",
        }
        for k, pattern in key_map.items():
            v = parse_auc(fpath, pattern)
            if v is not None:
                results[k].append(v)
            else:
                results[k].append(float("nan"))

    return results


def summarise(values: list[float], label: str) -> str:
    arr = np.array([v for v in values if not np.isnan(v)])
    if len(arr) == 0:
        return f"  {label:<40} n=0  (no data)"
    return (f"  {label:<40} "
            f"mean={arr.mean():.4f}  std={arr.std():.4f}  "
            f"n={len(arr)}  [{arr.min():.4f}, {arr.max():.4f}]")


def main():
    for task, task_label in [("pusht", "Push-T"), ("tworoom", "TwoRoom")]:
        for regime, regime_label in [("indist", "In-distribution"), ("ood", "OOD")]:
            print(f"\n{'='*70}")
            print(f"{task_label} — {regime_label}")
            print(f"{'='*70}")
            res = collect_seeds(task, regime)

            available = {k: [v for v in vals if not np.isnan(v)]
                        for k, vals in res.items()}
            n_seeds = {k: len(v) for k, v in available.items()}
            print(f"Seeds with data: "
                  f"fd4={n_seeds['fd4']}  fd5={n_seeds['fd5']}  "
                  f"fd6={n_seeds['fd6']}  fd7={n_seeds['fd7']}")

            for k, label in [
                ("emb_cost", "c_emb (baseline)"),
                ("fd4", "fd4  OMP centroid (behavioral)"),
                ("fd5", "fd5  OMP activation (knowledge)"),
                ("fd6", "fd6  SAE centroid (strategy)"),
                ("fd7", "fd7  SAE activation"),
            ]:
                print(summarise(res[k], label))

            # Delta comparisons
            fd4 = np.array([v for v in res["fd4"] if not np.isnan(v)])
            fd5 = np.array([v for v in res["fd5"] if not np.isnan(v)])
            fd6 = np.array([v for v in res["fd6"] if not np.isnan(v)])
            fd7 = np.array([v for v in res["fd7"] if not np.isnan(v)])

            if len(fd4) > 0 and len(fd6) > 0:
                # Per-seed delta (only where both available)
                d46 = fd4[:len(fd6)] - fd6
                print(f"\n  fd4 − fd6 (OMP centroid advantage over SAE): "
                      f"mean={d46.mean():+.4f}  std={d46.std():.4f}")
            if len(fd5) > 0 and len(fd7) > 0:
                d57 = fd5[:len(fd7)] - fd7
                print(f"  fd5 − fd7 (OMP act advantage over SAE act):   "
                      f"mean={d57.mean():+.4f}  std={d57.std():.4f}")
            if len(fd6) > 0 and len(fd5) > 0:
                d65 = fd6[:len(fd5)] - fd5
                print(f"  fd6 − fd5 (SAE centroid vs OMP activation):   "
                      f"mean={d65.mean():+.4f}  std={d65.std():.4f}")


if __name__ == "__main__":
    main()
