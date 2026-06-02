# Section 4: Runtime WM Monitoring

This directory reproduces §4 of the paper: runtime failure detection and adaptive
replanning using centroid-based signals in LeWorldModel.

## Documentation

Reproduction instructions are in the **[top-level README](../README.md)** under
"Section 4 — Runtime WM Monitoring". Detailed numerical results and signal
definitions are in **[RESULTS.md](RESULTS.md)**. **[CHANGES.md](CHANGES.md)**
documents additions made in response to reviewer feedback.

## Quick start

```bash
conda activate wmcentroids
export STABLEWM_HOME=/path/to/storage

# Full pipeline: feature dict build + 7 parallel eval jobs + aggregation
./run_experiments.sh pusht     # Push-T
./run_experiments.sh tworoom   # TwoRoom
./run_experiments.sh both      # both sequentially

# Analyse results
python analyse_gap_results.py    # Push-T AUC table (Table 1)
python analyse_gap_tworoom.py    # TwoRoom AUC table

# OOD calibration analysis (Table 2 / adaptive replanning section)
./run_ood_adaptive.sh pusht
./run_ood_adaptive.sh tworoom
python analyse_ood_adaptive.py --task pusht
python analyse_ood_adaptive.py --task tworoom

# Layer-selection analysis
python analyse_calib_layer_selection.py

# Ablations
./run_rand_proj_ablation.sh          # W2: random-projection ablation
./run_sae_multiseed.sh               # Multi-seed SAE (sae-cen, sae-act rows)
python analyse_sae_results.py        # Aggregate SAE multi-seed AUC
```

## File map

```
section4_wm_monitoring/
├── run_experiments.sh              # main pipeline (feature dict + eval + aggregation)
├── run_ood_adaptive.sh             # OOD per-episode logging for adaptive replanning
├── run_rand_proj_ablation.sh       # random-projection ablation
├── run_sae_multiseed.sh            # multi-seed SAE eval runs
├── build_feature_dictionary.py     # learns centroid dictionary from training episodes
├── build_sae_from_existing.py      # fast path: fit SAEs on an existing feature_dicts.pt
├── eval_feature_dict.py            # evaluates all monitoring signals (FD1–FD7)
├── eval_new_experiments.py         # extended diagnostics (calib_act_cos, mixed K/B)
├── centroids.py                    # centroid hook and computation utilities
├── sae.py                          # sparse autoencoder (TopK SAE)
├── jepa.py                         # JEPA model definition
├── module.py                       # model modules (ARPredictor, Embedder, MLP)
├── analyse_gap_results.py          # aggregate Push-T AUC table (Table 1)
├── analyse_gap_tworoom.py          # aggregate TwoRoom AUC table
├── analyse_ood_adaptive.py         # OOD calibration stratification (Table 2)
├── analyse_calib_layer_selection.py # layer-selection strategies for c_cen
├── analyse_rand_proj_ablation.py   # random-projection ablation results
├── analyse_sae_results.py          # multi-seed SAE AUC aggregation
└── config/eval/                    # Hydra configs for eval_feature_dict.py
    ├── pusht.yaml
    ├── tworoom.yaml
    └── ...
```

> **Note:** `train.py` is not included — training LeWM from scratch is not
> required. Pretrained checkpoints are downloaded automatically by the pipeline.
