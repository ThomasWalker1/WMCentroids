#!/usr/bin/env python3
"""OOD adaptive replanning analysis.

Compares OOD budget=100 (baseline) vs budget=200 (extended) across seeds,
stratified by two trigger signals:
  - c_cen  : calibration_cos at the chosen encoder layer
  - omp-cen: centroid_goal_code_cos (mean across layers)

Usage:
    python analyse_ood_adaptive.py [--task pusht|tworoom|both] [--layer L0|best]
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

STABLEWM_HOME = Path(os.environ.get("STABLEWM_HOME", str(Path.home() / ".stable-wm")))
SEEDS = [40, 41, 42, 43, 44]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_log(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with path.open() as f:
            d = json.load(f)
        if "episode_successes" not in d or "log" not in d:
            return None
        if len(d["episode_successes"]) == 0:
            return None
        return d
    except Exception:
        return None


def extract_per_episode(log_data: dict, layer: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (successes, calib_at_step1, omp_cen_at_step1) arrays aligned by episode index."""
    successes = np.array(log_data["episode_successes"], dtype=float)
    n_ep = len(successes)

    entries = log_data["log"]
    seen: dict = {}
    ep_steps: dict[int, list] = {}
    for e in entries:
        fp = tuple(e["fingerprint"])
        if fp not in seen:
            seen[fp] = len(seen)
        ep_idx = seen[fp]
        ep_steps.setdefault(ep_idx, []).append(e)

    calib = np.full(n_ep, np.nan)
    omp_cen = np.full(n_ep, np.nan)

    for ep_idx, steps in ep_steps.items():
        if ep_idx >= n_ep:
            continue
        # Use step index 1 (second receding-horizon call) if available
        step = steps[1] if len(steps) > 1 else steps[0]

        cal = step.get("calibration_cos", [])
        if isinstance(cal, list) and len(cal) > layer and not np.isnan(cal[layer]):
            calib[ep_idx] = cal[layer]

        gc = step.get("centroid_goal_code_cos_per_layer")
        if gc and isinstance(gc, list):
            vals = [v for v in gc if v is not None and not np.isnan(v)]
            if vals:
                omp_cen[ep_idx] = float(np.mean(vals))

    return successes, calib, omp_cen


def adaptive_replan_stats(
    suc_base: np.ndarray,
    suc_ext: np.ndarray,
    signal: np.ndarray,
    label: str,
    pctile: float = 25.0,
) -> dict:
    n = min(len(suc_base), len(suc_ext))
    suc_base = suc_base[:n]
    suc_ext = suc_ext[:n]
    signal = signal[:n]

    valid = ~np.isnan(signal) & ~np.isnan(suc_base) & ~np.isnan(suc_ext)
    if valid.sum() < 10:
        return {"label": label, "error": f"only {valid.sum()} valid episodes"}

    thresh = float(np.nanpercentile(signal[valid], pctile))
    low = (signal < thresh) & valid
    high = (signal >= thresh) & valid

    results = {
        "label": label,
        "n_total": int(valid.sum()),
        "thresh": thresh,
        "sr_all_base": float(suc_base[valid].mean()),
        "sr_all_ext": float(suc_ext[valid].mean()),
        "sr_all_delta": float(suc_ext[valid].mean() - suc_base[valid].mean()),
    }
    for grp, mask in [("low", low), ("high", high)]:
        if mask.sum() > 0:
            results[f"n_{grp}"] = int(mask.sum())
            results[f"sr_{grp}_base"] = float(suc_base[mask].mean())
            results[f"sr_{grp}_ext"] = float(suc_ext[mask].mean())
            results[f"sr_{grp}_delta"] = float(suc_ext[mask].mean() - suc_base[mask].mean())
    return results


def print_stats(r: dict) -> None:
    if "error" in r:
        print(f"  [{r['label']}] {r['error']}")
        return
    print(f"  [{r['label']}]  n={r['n_total']}  thresh={r['thresh']:.4f}")
    print(f"    {'Group':<12}  {'n':>4}  {'SR(base)':>9}  {'SR(ext)':>9}  {'delta':>7}")
    for grp in ("high", "low"):
        n_g = r.get(f"n_{grp}")
        if n_g is None:
            continue
        sr_b = r.get(f"sr_{grp}_base", float("nan"))
        sr_e = r.get(f"sr_{grp}_ext", float("nan"))
        d = r.get(f"sr_{grp}_delta", float("nan"))
        print(f"    {grp:<12}  {n_g:>4}  {sr_b:>9.4f}  {sr_e:>9.4f}  {d:>+7.4f}")
    print(f"    {'all':<12}  {r['n_total']:>4}  {r['sr_all_base']:>9.4f}  "
          f"{r['sr_all_ext']:>9.4f}  {r['sr_all_delta']:>+7.4f}")


# ---------------------------------------------------------------------------
# Per-task analysis
# ---------------------------------------------------------------------------

def analyse_task(task: str, layer: int = 0) -> None:
    gap = STABLEWM_HOME / task / "gap_exp"
    print(f"\n{'=' * 72}")
    print(f"OOD ADAPTIVE REPLANNING — {task.upper()}  (c_cen layer=L{layer}, omp-cen mean)")
    print(f"{'=' * 72}")
    print(f"  budget=100 (baseline) vs budget=200 (extended), goal_offset=75\n")

    seed_results_calib: list[dict] = []
    seed_results_omp: list[dict] = []

    for seed in SEEDS:
        base_path = gap / f"ood_rerun_s{seed}.log.json"
        ext_path = gap / f"ood_budget200_s{seed}.log.json"

        base = load_log(base_path)
        ext = load_log(ext_path)

        if base is None:
            print(f"  seed={seed}: baseline log missing ({base_path.name}) — skipping.")
            continue
        if ext is None:
            print(f"  seed={seed}: extended log missing ({ext_path.name}) — skipping.")
            continue

        suc_b, calib_b, omp_b = extract_per_episode(base, layer=layer)
        suc_e, _, _ = extract_per_episode(ext, layer=layer)

        r_calib = adaptive_replan_stats(suc_b, suc_e, calib_b, f"seed={seed} c_cen")
        r_omp = adaptive_replan_stats(suc_b, suc_e, omp_b, f"seed={seed} omp-cen")

        print(f"  --- seed={seed} ---")
        print_stats(r_calib)
        print_stats(r_omp)

        if "error" not in r_calib:
            seed_results_calib.append(r_calib)
        if "error" not in r_omp:
            seed_results_omp.append(r_omp)

    # Aggregate across seeds
    for label, results in [("c_cen", seed_results_calib), ("omp-cen", seed_results_omp)]:
        if len(results) < 2:
            continue
        print(f"\n  AGGREGATE ({label}, {len(results)} seeds):")
        for grp in ("low", "high", "all"):
            key_b = f"sr_{grp}_base" if grp != "all" else "sr_all_base"
            key_e = f"sr_{grp}_ext" if grp != "all" else "sr_all_ext"
            key_d = f"sr_{grp}_delta" if grp != "all" else "sr_all_delta"
            vals_b = [r[key_b] for r in results if key_b in r]
            vals_e = [r[key_e] for r in results if key_e in r]
            vals_d = [r[key_d] for r in results if key_d in r]
            if vals_d:
                print(f"    {grp:<8}  SR(base)={np.mean(vals_b):.4f}±{np.std(vals_b):.4f}  "
                      f"SR(ext)={np.mean(vals_e):.4f}±{np.std(vals_e):.4f}  "
                      f"delta={np.mean(vals_d):+.4f}±{np.std(vals_d):.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="both", choices=["pusht", "tworoom", "both"])
    parser.add_argument("--layer", default="0", help="Encoder layer index for c_cen (int or 'best')")
    args = parser.parse_args()

    try:
        layer = int(args.layer)
    except ValueError:
        layer = 0  # fallback; "best" would require AUC sweep

    tasks = ["pusht", "tworoom"] if args.task == "both" else [args.task]
    for task in tasks:
        analyse_task(task, layer=layer)


if __name__ == "__main__":
    main()
