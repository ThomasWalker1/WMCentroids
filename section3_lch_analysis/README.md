# Section 3: LCH Centroid Analysis

This directory reproduces §3 of the paper: structural analysis of LCH centroids
in the LeWorldModel encoder and predictor.

## Documentation

- **[EXPERIMENTS.md](EXPERIMENTS.md)** — full description of each experiment,
  method, arguments, and expected outputs
- **[RESULTS.md](RESULTS.md)** — numerical results with interpretation
- **[OMITTED_EXPERIMENTS.md](OMITTED_EXPERIMENTS.md)** — experiments run but not
  included in the paper, with rationale

## Quick start

```bash
conda activate wmcentroids
export STABLEWM_HOME=/path/to/storage   # where checkpoints and datasets live

# Section 3 experiments (Figures 2, 3, 4)
./run_exp1.sh pusht 0 1 2               # Encoder ↔ predictor alignment (Fig. 3)
./run_exp5.sh pusht 0 1 2 3 4           # Expert vs. shuffled structure (Fig. 4)
./run_exp6.sh pusht 0 --animate         # Pixel-space saliency maps (Fig. 2)
```

See [EXPERIMENTS.md](EXPERIMENTS.md) for the full usage guide, including
activation baselines (`run_exp1_activations.sh`, `run_exp5_activations.sh`),
all supported environments (`pusht`, `tworooms`, `cube`, `reacher`), and
individual script arguments.

## File map

```
section3_lch_analysis/
├── compute_centroids.py          # hook + CLI for computing encoder/predictor centroids
├── compute_activations.py        # hook + CLI for computing MLP-block activations (baseline)
├── analyze_centroids.py          # static + animated visualisations for a single run
├── run_centroids.sh              # download checkpoint + dataset, compute centroids
├── run_exp1.sh                   # → experiments/exp1_alignment.py
├── run_exp1_activations.sh       # → experiments/exp1_alignment_activations.py
├── run_exp5.sh                   # → experiments/exp5_expert_vs_random.py
├── run_exp5_activations.sh       # → experiments/exp5_expert_vs_random_activations.py
├── run_exp6.sh                   # → experiments/exp6_pixel_saliency.py
├── all_experiments.sh            # run all three centroid experiments
├── jepa.py                       # JEPA model definition (used by compute_centroids.py)
├── module.py                     # model modules (ARPredictor, Embedder, MLP)
├── utils.py                      # shared utilities
└── experiments/
    ├── exp1_alignment.py
    ├── exp1_alignment_activations.py
    ├── exp5_expert_vs_random.py
    ├── exp5_expert_vs_random_activations.py
    └── exp6_pixel_saliency.py
```

> **Note:** This directory does not include `train.py` or `eval.py` — training
> LeWM from scratch is not required to reproduce the centroid analysis.
> Pretrained checkpoints are downloaded automatically by `run_centroids.sh`.
