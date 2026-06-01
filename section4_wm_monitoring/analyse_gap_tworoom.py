"""analyse_gap_tworoom.py

Aggregates tworoom gap-experiment results (mirrors analyse_gap_results.py for PushT).

  Gap-A  Multi-seed in-distribution (seeds 40–44)
  Gap-B  Clean OOD (seed=42, eval_budget=100, offset=75)
  Gap-C  Adaptive replanning (budget=50 vs 100, seed=42, in-dist)

All files are read from $STABLEWM_HOME/tworoom/gap_exp/.
"""

import json
import os
import re
from pathlib import Path

import numpy as np

os.environ.setdefault("STABLEWM_HOME", str(Path.home() / ".stable-wm"))

_QUAD_KEYS = ["healthy", "planning_fail", "perception_fail", "compound"]
_QUAD_PATTERNS = [
    r"enc_high\s*/\s*pred_high.*?(\d+)\s+(\d+)\s+(\d+)",
    r"enc_high\s*/\s*pred_low.*?(\d+)\s+(\d+)\s+(\d+)",
    r"enc_low\s*/\s*pred_high.*?(\d+)\s+(\d+)\s+(\d+)",
    r"enc_low\s*/\s*pred_low.*?(\d+)\s+(\d+)\s+(\d+)",
]

_ACT_QUAD_PATTERNS = [
    r"act_know_high\s*/\s*act_behav_high.*?(\d+)\s+(\d+)\s+(\d+)",
    r"act_know_high\s*/\s*act_behav_low.*?(\d+)\s+(\d+)\s+(\d+)",
    r"act_know_low\s*/\s*act_behav_high.*?(\d+)\s+(\d+)\s+(\d+)",
    r"act_know_low\s*/\s*act_behav_low.*?(\d+)\s+(\d+)\s+(\d+)",
]


def _parse_quadrant_block(section: str, patterns: list) -> dict | None:
    result = {}
    for key, pat in zip(_QUAD_KEYS, patterns):
        m = re.search(pat, section)
        if m:
            total, success = int(m.group(1)), int(m.group(2))
            result[key] = success / total if total > 0 else float("nan")
        else:
            result[key] = float("nan")
    return result if any(not np.isnan(v) for v in result.values()) else None


def _parse_quadrant_counts(txt: str, parse_fn) -> dict | None:
    section_m = re.search(r"--- E2: Encoder vs\. predictor failure attribution ---"
                          r"(.*?)(?=\n---|\Z)", txt, re.DOTALL)
    if not section_m:
        return None
    body = section_m.group(1)
    patterns = _QUAD_PATTERNS
    if parse_fn is _parse_activation_quadrant_sr:
        act_m = re.search(r"Pure activation quadrant(.*?)(?=\n\s*Pearson|\n---|\Z)",
                          body, re.DOTALL)
        if not act_m:
            return None
        body = act_m.group(1)
        patterns = _ACT_QUAD_PATTERNS
    result = {}
    for key, pat in zip(_QUAD_KEYS, patterns):
        m = re.search(pat, body)
        result[key] = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    return result if any(v[0] > 0 for v in result.values()) else None


def _parse_quadrant_sr(txt: str) -> dict | None:
    section_m = re.search(r"--- E2: Encoder vs\. predictor failure attribution ---"
                          r"(.*?)(?=\n---|\Z)", txt, re.DOTALL)
    if not section_m:
        return None
    return _parse_quadrant_block(section_m.group(1), _QUAD_PATTERNS)


def _parse_activation_quadrant_sr(txt: str) -> dict | None:
    section_m = re.search(r"--- E2: Encoder vs\. predictor failure attribution ---"
                          r"(.*?)(?=\n---|\Z)", txt, re.DOTALL)
    if not section_m:
        return None
    act_m = re.search(r"Pure activation quadrant(.*?)(?=\n\s*Pearson|\n---|\Z)",
                      section_m.group(1), re.DOTALL)
    if not act_m:
        return None
    return _parse_quadrant_block(act_m.group(1), _ACT_QUAD_PATTERNS)


def _pooled_counts(seed_files: dict, section_pat: str,
                   patterns: list) -> dict:
    totals = {k: [0, 0] for k in _QUAD_KEYS}
    for seed, path in seed_files.items():
        txt = _read_file(path)
        if txt is None:
            continue
        sec_m = re.search(section_pat, txt, re.DOTALL)
        if not sec_m:
            continue
        section = sec_m.group(1)
        for key, pat in zip(_QUAD_KEYS, patterns):
            m = re.search(pat, section)
            if m:
                totals[key][0] += int(m.group(1))
                totals[key][1] += int(m.group(2))
    return {k: tuple(v) for k, v in totals.items()}
_BASE = Path(os.environ["STABLEWM_HOME"]) / "tworoom"
_GAP = _BASE / "gap_exp"


# ---------------------------------------------------------------------------
# Parsing helpers  (identical to analyse_gap_results.py)
# ---------------------------------------------------------------------------

def _parse_sr(txt: str) -> float | None:
    m = re.search(r"'success_rate':\s*([\d.]+)", txt)
    if m:
        return float(m.group(1))
    m = re.search(r"success_rate['\"]:\s*([\d.]+)", txt)
    return float(m.group(1)) if m else None


def _read_file(path: Path) -> str | None:
    if not path.exists():
        return None
    return path.read_text()


def _extract_metrics(txt: str) -> dict:
    out = {}
    out["sr"] = _parse_sr(txt)

    m = re.search(r"emb_cost.*?AUC=([0-9.]+)", txt)
    out["emb_cost_auc"] = float(m.group(1)) if m else None

    m = re.search(r"pred_L0_cos.*?AUC=([0-9.]+)", txt)
    out["pred_L0_auc"] = float(m.group(1)) if m else None

    m = re.search(r"calib_L0_cos.*?AUC=([0-9.]+)", txt)
    out["calib_L0_auc"] = float(m.group(1)) if m else None

    m = re.search(r"centroid_goal_code_cos \(FD4\).*?AUC=([0-9.]+)", txt)
    out["fd4_mean_auc"] = float(m.group(1)) if m else None

    section = re.search(
        r"Per-layer centroid goal code cosine AUC.*?(?=\n---|\Z)", txt, re.DOTALL
    )
    if section:
        sec = section.group(0)
        m = re.search(r"L\s*9\s+([\d.]+)", sec)
        out["fd4_L9_auc"] = float(m.group(1)) if m else None
    else:
        out["fd4_L9_auc"] = None

    m = re.search(r"activation_goal_code_cos \(FD5\).*?AUC=([0-9.]+)", txt)
    out["fd5_mean_auc"] = float(m.group(1)) if m else None

    m = re.search(r"Logistic\(calib \+ fd4_L9\) CV AUC=([0-9.]+)", txt)
    out["combo_auc"] = float(m.group(1)) if m else None

    m = re.search(r"All-layer probe CV AUC=([0-9.]+)", txt)
    out["multilayer_auc"] = float(m.group(1)) if m else None

    m = re.search(r"SR overall:\s+([\d.]+)", txt)
    out["gap3_sr_all"] = float(m.group(1)) if m else None
    m = re.search(r"SR high-calib[^:]*:\s+([\d.]+)", txt)
    out["gap3_sr_high"] = float(m.group(1)) if m else None
    m = re.search(r"SR low-calib[^:]*:\s+([\d.]+)", txt)
    out["gap3_sr_low"] = float(m.group(1)) if m else None

    m = re.search(r"Best calibration layer: L\d+ \(AUC=([0-9.]+)\)", txt)
    out["calib_best_auc"] = float(m.group(1)) if m else None

    m = re.search(r"calib_act_cos \(embedding analogue\)\s+AUC=([0-9.]+)", txt)
    out["calib_act_auc"] = float(m.group(1)) if m else None

    m = re.search(r"Pearson r\(calib_L0_cos, calib_act_cos\) = ([0-9.]+)", txt)
    out["calib_r"] = float(m.group(1)) if m else None

    return out


def _agg(values):
    v = [x for x in values if x is not None and not np.isnan(x)]
    if not v:
        return float("nan"), float("nan"), 0
    return float(np.mean(v)), float(np.std(v)), len(v)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 72)
    print("TWOROOM GAP EXPERIMENT RESULTS AGGREGATION")
    print("=" * 72)

    # ------------------------------------------------------------------
    # Gap-A: Multi-seed in-distribution
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("GAP-A: MULTI-SEED IN-DISTRIBUTION (seeds 40–44)")
    print("=" * 72)

    seed_files = {s: _GAP / f"indist_s{s}.txt" for s in [40, 41, 42, 43, 44]}
    v2_files   = {s: _GAP / f"indist_s{s}_v2.txt" for s in [40, 41, 42, 43, 44]}

    seed_metrics: dict[int, dict] = {}
    for seed, path in seed_files.items():
        txt = _read_file(path)
        if txt is None:
            print(f"  seed={seed}: FILE NOT FOUND ({path})")
            continue
        m = _extract_metrics(txt)
        seed_metrics[seed] = m
        print(f"  seed={seed}: SR={m.get('sr', '?')}  "
              f"calib_L0={m.get('calib_L0_auc', '?')}  "
              f"fd4_L9={m.get('fd4_L9_auc', '?')}  "
              f"combo={m.get('combo_auc', '?')}")

    if len(seed_metrics) >= 2:
        keys = ["sr", "emb_cost_auc", "pred_L0_auc", "calib_L0_auc",
                "fd4_L9_auc", "fd4_mean_auc", "combo_auc", "multilayer_auc"]
        print(f"\n  {'Metric':<28}  {'Mean':>7}  {'±Std':>7}  {'n':>3}  "
              f"{'Min':>7}  {'Max':>7}")
        print("  " + "-" * 65)
        for key in keys:
            vals = [seed_metrics[s].get(key) for s in sorted(seed_metrics)]
            mean, std, n = _agg(vals)
            valid_vals = [v for v in vals if v is not None and not np.isnan(v)]
            lo = min(valid_vals) if valid_vals else float("nan")
            hi = max(valid_vals) if valid_vals else float("nan")
            print(f"  {key:<28}  {mean:>7.4f}  {std:>7.4f}  {n:>3}  "
                  f"{lo:>7.4f}  {hi:>7.4f}")

    # --- W5: c_act in-distribution (from v2 files with E5b) ---
    v2_metrics: dict[int, dict] = {}
    for seed, path in v2_files.items():
        txt = _read_file(path)
        if txt is None:
            continue
        v2_metrics[seed] = _extract_metrics(txt)

    if v2_metrics:
        print(f"\n  In-distribution c_calib (best layer) vs c_act (W5, from v2 runs):")
        calib_vals = [v2_metrics[s].get("calib_best_auc") for s in sorted(v2_metrics)]
        act_vals   = [v2_metrics[s].get("calib_act_auc")  for s in sorted(v2_metrics)]
        cb_m, cb_s, cb_n = _agg(calib_vals)
        ca_m, ca_s, ca_n = _agg(act_vals)
        print(f"    c_calib best AUC (in-dist): {cb_m:.4f} ± {cb_s:.4f}  (n={cb_n})")
        print(f"    c_act AUC        (in-dist): {ca_m:.4f} ± {ca_s:.4f}  (n={ca_n})")
        print(f"    Δ(c_calib-c_act):           {cb_m-ca_m:+.4f}")
        for s in sorted(v2_metrics):
            cb = v2_metrics[s].get("calib_best_auc", float("nan"))
            ca = v2_metrics[s].get("calib_act_auc",  float("nan"))
            r  = v2_metrics[s].get("calib_r",        float("nan"))
            if not np.isnan(ca):
                print(f"      seed={s}: c_calib_best={cb:.4f}  c_act={ca:.4f}  "
                      f"Δ={cb-ca:+.4f}  r={r:.4f}")

    # ------------------------------------------------------------------
    # Gap-B: Clean OOD
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("GAP-B: CLEAN OOD BASELINE (seed=42, eval_budget=100, offset=75)")
    print("=" * 72)
    ood_txt = _read_file(_GAP / "ood_clean_s42.txt")
    if ood_txt is None:
        print("  FILE NOT FOUND — job may still be running.")
    else:
        m = _extract_metrics(ood_txt)
        print(f"  SR={m.get('sr', '?')}")
        for k, label in [("emb_cost_auc", "emb_cost_auc"),
                         ("pred_L0_auc",  "pred_L0_auc"),
                         ("calib_L0_auc", "calib_L0_auc"),
                         ("fd4_mean_auc", "fd4_mean_auc"),
                         ("fd4_L9_auc",   "fd4_L9_auc"),
                         ("combo_auc",    "combo_auc"),
                         ("multilayer_auc", "multilayer_auc")]:
            print(f"  {label:<22} = {m.get(k, '?')}")

        section_start = ood_txt.find("==== FEATURE DICTIONARY ANALYSIS ====")
        if section_start >= 0:
            print("\n  --- Full OOD analysis (first 80 lines) ---")
            section = ood_txt[section_start:section_start + 4000]
            for line in section.splitlines()[:80]:
                print("  " + line)

    # ------------------------------------------------------------------
    # Gap-C: Adaptive replanning
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("GAP-C: ADAPTIVE REPLANNING — budget=100 vs budget=50 (seed=42, in-dist)")
    print("=" * 72)
    b100_txt = _read_file(_GAP / "indist_s42_budget100.txt")
    b50_txt  = _read_file(_GAP / "indist_s42.txt")

    if b100_txt is None:
        print("  budget=100 FILE NOT FOUND — job may still be running.")
    else:
        m100 = _extract_metrics(b100_txt)
        sr50 = _extract_metrics(b50_txt)["sr"] if b50_txt else None

        print(f"  SR (budget=50,  2 steps) = {sr50}")
        print(f"  SR (budget=100, 4 steps) = {m100.get('sr', '?')}")
        if sr50 is not None and m100.get("sr") is not None:
            delta = m100["sr"] - sr50
            print(f"  SR delta (extra 2 steps): {delta:+.1f}")

        print(f"\n  GAP-3 adaptive replan (from budget=100 analysis):")
        print(f"    SR all episodes:     {m100.get('gap3_sr_all', '?')}")
        print(f"    SR high-calib eps:   {m100.get('gap3_sr_high', '?')}")
        print(f"    SR low-calib eps:    {m100.get('gap3_sr_low', '?')}")

    # JSON-log comparison if available
    b50_log  = _GAP / "indist_s42.log.json"
    b100_log = _GAP / "indist_s42_budget100.log.json"
    if b50_log.exists() and b100_log.exists():
        print("\n  JSON log comparison:")
        with b50_log.open() as f:
            b50_data = json.load(f)
        with b100_log.open() as f:
            b100_data = json.load(f)

        suc50  = np.array(b50_data["episode_successes"],  dtype=float)
        suc100 = np.array(b100_data["episode_successes"], dtype=float)
        n = min(len(suc50), len(suc100))
        suc50, suc100 = suc50[:n], suc100[:n]
        print(f"  Matched episodes: {n}")
        print(f"  SR 2-step: {suc50.mean():.4f}  SR 4-step: {suc100.mean():.4f}  "
              f"delta={suc100.mean()-suc50.mean():+.4f}")

    # ------------------------------------------------------------------
    # Gap-D: OOD multi-seed aggregation (seeds 40, 41, 42, 43, 44)
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("GAP-D: OOD MULTI-SEED AGGREGATION (seeds 40, 41, 42, 43, 44)")
    print("=" * 72)

    ood_seed_files = {
        42: _GAP / "ood_clean_s42.txt",
        40: _GAP / "ood_clean_s40.txt",
        41: _GAP / "ood_clean_s41.txt",
        43: _GAP / "ood_clean_s43.txt",
        44: _GAP / "ood_clean_s44.txt",
    }
    ood_seed_metrics: dict[int, dict] = {}
    for seed, path in ood_seed_files.items():
        txt = _read_file(path)
        if txt is None:
            print(f"  seed={seed}: FILE NOT FOUND — run OOD multi-seed jobs first.")
            continue
        m = _extract_metrics(txt)
        ood_seed_metrics[seed] = m
        print(f"  seed={seed}: SR={m.get('sr', '?')}  "
              f"fd4_mean={m.get('fd4_mean_auc', '?')}  "
              f"fd5_mean={m.get('fd5_mean_auc', '?')}  "
              f"emb_cost={m.get('emb_cost_auc', '?')}")

    if len(ood_seed_metrics) >= 2:
        ood_keys = ["sr", "emb_cost_auc", "pred_L0_auc", "calib_L0_auc",
                    "fd4_mean_auc", "fd4_L9_auc", "combo_auc", "multilayer_auc",
                    "fd5_mean_auc"]
        print(f"\n  {'Metric':<28}  {'Mean':>7}  {'±Std':>7}  {'n':>3}  "
              f"{'Min':>7}  {'Max':>7}")
        print("  " + "-" * 65)
        for key in ood_keys:
            vals = [ood_seed_metrics[s].get(key) for s in sorted(ood_seed_metrics)]
            mean, std, n = _agg(vals)
            valid_vals = [v for v in vals if v is not None and not np.isnan(v)]
            lo = min(valid_vals) if valid_vals else float("nan")
            hi = max(valid_vals) if valid_vals else float("nan")
            print(f"  {key:<28}  {mean:>7.4f}  {std:>7.4f}  {n:>3}  "
                  f"{lo:>7.4f}  {hi:>7.4f}")

        # fd4 vs fd5 OOD comparison
        fd4_vals = [ood_seed_metrics[s].get("fd4_mean_auc") for s in sorted(ood_seed_metrics)]
        fd5_vals = [ood_seed_metrics[s].get("fd5_mean_auc") for s in sorted(ood_seed_metrics)]
        fd4_m, fd4_s, fd4_n = _agg(fd4_vals)
        fd5_m, fd5_s, fd5_n = _agg(fd5_vals)
        print(f"\n  OOD fd4 vs fd5 (centroid vs activation goal-code):")
        print(f"    fd4 mean AUC: {fd4_m:.4f} ± {fd4_s:.4f}")
        print(f"    fd5 mean AUC: {fd5_m:.4f} ± {fd5_s:.4f}")
        print(f"    Δ(fd4-fd5):   {fd4_m-fd5_m:+.4f}")

        # c_calib (best layer) vs c_act OOD comparison (W5)
        calib_best_vals = [ood_seed_metrics[s].get("calib_best_auc") for s in sorted(ood_seed_metrics)]
        calib_act_vals  = [ood_seed_metrics[s].get("calib_act_auc")  for s in sorted(ood_seed_metrics)]
        cb_m, cb_s, cb_n = _agg(calib_best_vals)
        ca_m, ca_s, ca_n = _agg(calib_act_vals)
        print(f"\n  OOD c_calib (best layer) vs c_act (embedding analogue):")
        print(f"    c_calib best AUC: {cb_m:.4f} ± {cb_s:.4f}  (n={cb_n})")
        print(f"    c_act AUC:        {ca_m:.4f} ± {ca_s:.4f}  (n={ca_n})")
        print(f"    Δ(c_calib-c_act): {cb_m-ca_m:+.4f}")
        for s in sorted(ood_seed_metrics):
            cb = ood_seed_metrics[s].get("calib_best_auc", float("nan"))
            ca = ood_seed_metrics[s].get("calib_act_auc",  float("nan"))
            r  = ood_seed_metrics[s].get("calib_r",        float("nan"))
            print(f"      seed={s}: c_calib_best={cb:.4f}  c_act={ca:.4f}  "
                  f"Δ={cb-ca:+.4f}  r={r:.4f}")

    # ------------------------------------------------------------------
    # Gap-E: Multi-seed OOD quadrant analysis (W6)
    # ------------------------------------------------------------------
    _E2_PAT = (r"--- E2: Encoder vs\. predictor failure attribution ---"
               r"(.*?)(?=\n---|\Z)")

    print("\n" + "=" * 72)
    print("GAP-E: MULTI-SEED OOD QUADRANT ANALYSIS (seeds 40–44)")
    print("=" * 72)

    def _report_quadrant_multiseed(label, parse_fn, section_pat, patterns):
        print(f"\n  --- {label} ---")
        quad_per_seed = {}
        pooled = {k: [0, 0] for k in _QUAD_KEYS}
        for seed, path in ood_seed_files.items():
            txt = _read_file(path)
            if txt is None:
                continue
            q = parse_fn(txt)
            if q is not None:
                quad_per_seed[seed] = q
                sr_pct = {k: f"{v*100:.1f}%" if not np.isnan(v) else "N/A"
                          for k, v in q.items()}
                print(f"    seed={seed}: "
                      f"healthy={sr_pct['healthy']}  "
                      f"plan_fail={sr_pct['planning_fail']}  "
                      f"percep_fail={sr_pct['perception_fail']}  "
                      f"compound={sr_pct['compound']}")
                counts = _parse_quadrant_counts(txt, parse_fn)
                if counts:
                    for k in _QUAD_KEYS:
                        pooled[k][0] += counts[k][0]
                        pooled[k][1] += counts[k][1]

        if len(quad_per_seed) >= 2:
            print(f"\n    {'Quadrant':<28}  {'Mean SR':>8}  {'±Std':>7}  {'n':>3}")
            print("    " + "-" * 55)
            for key in _QUAD_KEYS:
                vals = [quad_per_seed[s][key] for s in sorted(quad_per_seed)
                        if not np.isnan(quad_per_seed[s][key])]
                if not vals:
                    continue
                mn = float(np.mean(vals))
                sd = float(np.std(vals))
                print(f"    {key:<28}  {mn*100:>7.1f}%  {sd*100:>6.1f}%  {len(vals):>3}")

            print(f"\n    Pooled (all seeds combined):")
            for key in _QUAD_KEYS:
                tot, suc = pooled[key]
                if tot > 0:
                    print(f"      {key:<28}  {suc}/{tot}  ({suc/tot*100:.1f}%)")

    act_seed_files = {
        42: _GAP / "ood_clean_s42.txt",
        40: _GAP / "ood_act_s40.txt",
        41: _GAP / "ood_act_s41.txt",
        43: _GAP / "ood_act_s43.txt",
        44: _GAP / "ood_act_s44.txt",
    }

    _report_quadrant_multiseed(
        "Centroid axes: enc_L0_cos × pred_L0_cos",
        _parse_quadrant_sr,
        _E2_PAT,
        _QUAD_PATTERNS,
    )

    _orig_files = ood_seed_files.copy()
    ood_seed_files = act_seed_files
    _report_quadrant_multiseed(
        "Activation axes: fd5 best-layer × −emb_cost",
        _parse_activation_quadrant_sr,
        _E2_PAT + r".*?Pure activation quadrant(.*?)(?=\n\s*Pearson|\n---|\Z)",
        _ACT_QUAD_PATTERNS,
    )
    ood_seed_files = _orig_files

    print("\n" + "=" * 72)
    print("Done.")


if __name__ == "__main__":
    main()
