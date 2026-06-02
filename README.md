# WMCentroids: Runtime Behavioral Monitoring of JEPA World Models via Centroids

This repository provides code to reproduce the key results of the paper:

> **Runtime Behavioral Monitoring of JEPA World Models via Centroids**

**Abstract.** Detecting failures in World Model (WM)-based planning requires monitoring whether the model is behaviorally aligned with the current task—not just what representations it has learned. Intermediate activations capture representational state; sub-component Jacobian row-sums, or *centroids*, capture behavioral state and can be projected back to observation space as saliency maps. Applied to JEPA WMs, centroids reveal a structural dissociation: when the encoder correctly represents the goal but the predictor is not behaviorally oriented toward it, plans rarely succeed. A centroid calibration signal ($c_\text{cen}$) detects this misalignment at runtime with no labeled episodes, recovering +3–4 percentage points of success rate via adaptive replanning. The centroid advantage over activation-based signals is most pronounced under distribution shift and for structured navigation tasks.

---

## Repository Structure

```
WMCentroids/
├── README.md
├── environment.yml                 # unified conda environment
├── section3_lch_analysis/         # Section 3: LCH Centroid Analysis
├── section4_wm_monitoring/        # Section 4: Runtime WM Monitoring
└── appendixB_straightening/       # Appendix B: Centroid Regularization during Training
```

Each subdirectory is self-contained and maps directly to a section of the paper:

| Directory | Paper section | Key results |
|---|---|---|
| `section3_lch_analysis/` | §3 | Encoder↔predictor alignment (Fig. 3), expert vs. shuffled (Fig. 4), saliency maps (Fig. 2) |
| `section4_wm_monitoring/` | §4 | Feature dictionary diagnostics, AUC monitoring, adaptive replanning (Tab. 1–2) |
| `appendixB_straightening/` | App. B | Centroid curvature regularization, planning success on Point Maze and Push-T |

---

## Installation

### Prerequisites

- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Anaconda
- CUDA-capable GPU (recommended: NVIDIA A6000 or equivalent)
- MuJoCo 2.1 (required for Appendix B environments; see below)

### Conda Environment

Create and activate the shared environment:

```bash
conda env create -f environment.yml
conda activate wmcentroids
```

> **Note for Sections 3 & 4** — these sections additionally depend on two
> Galilai-group packages (`stable-worldmodel` and `stable-pretraining`) that are
> installed automatically via pip in the environment above.

### MuJoCo (Appendix B only)

Appendix B experiments use MuJoCo 210 for the Point Maze environment:

```bash
mkdir -p ~/.mujoco
wget https://mujoco.org/download/mujoco210-linux-x86_64.tar.gz -P ~/.mujoco/
cd ~/.mujoco && tar -xzvf mujoco210-linux-x86_64.tar.gz
```

Add to `~/.bashrc`:

```bash
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:~/.mujoco/mujoco210/bin
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/lib/nvidia
source ~/.bashrc
```

---

## Data

### Sections 3 & 4 — LeWorldModel Datasets (HuggingFace)

Sections 3 and 4 use HDF5 datasets hosted on HuggingFace alongside the pretrained
LeWM checkpoints. The `run_centroids.sh` script in `section3_lch_analysis/`
downloads them automatically. To download manually:

```bash
export STABLEWM_HOME=/path/to/storage   # defaults to ~/.stable-wm/ if unset

# Push-T (expert demonstrations)
hf download quentinll/lewm-pusht --local-dir $STABLEWM_HOME/hf_pusht --repo-type dataset

# TwoRoom
hf download quentinll/lewm-tworooms --local-dir $STABLEWM_HOME/hf_tworooms --repo-type dataset
```

Decompress `.tar.zst` archives with:

```bash
tar --zstd -xvf archive.tar.zst -C $STABLEWM_HOME
```

**Datasets used:**

| Dataset | Environments | Size (approx.) |
|---|---|---|
| `pusht_expert_train.h5` | Push-T | ~4 GB |
| `tworoom.h5` | TwoRoom | ~3 GB |
| `ogbench/cube_single_expert.h5` | Cube Single | ~6 GB |
| `reacher.h5` | Reacher | ~2 GB |

**Pretrained checkpoints** (required for Sections 3 & 4):

| Model | HuggingFace repo |
|---|---|
| LeWM Push-T | [quentinll/lewm-pusht](https://huggingface.co/quentinll/lewm-pusht) |
| LeWM TwoRoom | [quentinll/lewm-tworooms](https://huggingface.co/quentinll/lewm-tworooms) |
| LeWM Cube | [quentinll/lewm-cube](https://huggingface.co/quentinll/lewm-cube) |
| LeWM Reacher | [quentinll/lewm-reacher](https://huggingface.co/quentinll/lewm-reacher) |

The `run_centroids.sh` script downloads the checkpoint and converts it
automatically.

### Appendix B — DINO-WM Datasets (OSF)

Appendix B experiments use the datasets from [DINO-WM](https://github.com/gaoyuezhou/dino_wm).
Download from [OSF](https://osf.io/bmw48/?view_only=a56a296ce3b24cceaf408383a175ce28):

```bash
export DATASET_DIR=/path/to/data
```

Expected layout after download and extraction:

```
$DATASET_DIR/
├── deformable/
│   ├── granular/
│   └── rope/
├── point_maze/
├── pusht_noise/
└── wall_single/
```

---

## Reproducing Results

### Section 3 — LCH Centroid Analysis

**Directory:** `section3_lch_analysis/`

```bash
cd section3_lch_analysis
conda activate wmcentroids
export STABLEWM_HOME=/path/to/storage
```

**Figures 2, 3, 4** can be reproduced via three experiments:

#### Exp 1: Encoder ↔ Predictor Centroid Alignment (Figure 3)

Tests whether the predictor's centroids at time *t* predict the encoder's
centroids at *t+1*, validating behavioral alignment between the two components.

```bash
# Compute centroids and run alignment analysis (Push-T, episodes 0–2)
./run_exp1.sh pusht 0 1 2

# TwoRoom
./run_exp1.sh tworooms 0 1 2
```

Outputs: `outputs/exp1_alignment_pusht/r2_heatmap.pdf`, `r2_best_pred_layer.pdf`

#### Exp 5: Expert vs. Frame-Shuffled Centroid Structure (Figure 4)

Measures whether expert trajectories form more geometrically linear centroid
paths than temporally shuffled (null) trajectories.

```bash
# Push-T, 5 episodes
./run_exp5.sh pusht 0 1 2 3 4

# TwoRoom
./run_exp5.sh tworooms 0 1 2 3 4
```

Outputs: `outputs/exp5_expert_vs_random_pusht/metrics_per_layer.pdf`

#### Exp 6: Pixel-Space Centroid Saliency Maps (Figure 2)

Projects encoder centroids back to pixel space, producing observation-space
saliency maps that highlight task-relevant objects.

```bash
# Push-T, episode 0, with animation
./run_exp6.sh pusht 0 --animate

# TwoRoom
./run_exp6.sh tworooms 0 --animate
```

Outputs: `outputs/exp6_pixel_saliency_pusht_ep0/saliency/`, `saliency_video.mp4`

#### Run All Section 3 Experiments

```bash
./all_experiments.sh   # runs Exp 1, 5, 6 on tworooms (edit ENV to change)
```

**Activation baselines** (for direct comparison with centroids in Exps 1 & 5):

```bash
./run_exp1_activations.sh pusht 0 1 2
./run_exp5_activations.sh pusht 0 1 2 3 4
```

---

### Section 4 — Runtime WM Monitoring

**Directory:** `section4_wm_monitoring/`

Reproduces the feature-dictionary diagnostic results (Tables 1–2): AUC scores for
in-distribution and OOD detection, and adaptive replanning success rates.

```bash
cd section4_wm_monitoring
conda activate wmcentroids
export STABLEWM_HOME=/path/to/storage
```

**Requirements:** At least 7 CUDA-capable GPUs (7 eval jobs run in parallel;
each takes ~4 hours on an A6000). The feature dictionary build (~20 min) runs
first on a single GPU.

```bash
# Full pipeline for Push-T (feature dict + 7 eval jobs + aggregation)
./run_experiments.sh pusht

# Full pipeline for TwoRoom
./run_experiments.sh tworoom

# Both tasks sequentially (uses GPUs 0–6 for each)
./run_experiments.sh both
```

The script is idempotent: if a job's output file already exists it is skipped,
allowing resumption after interruptions.

**Pipeline steps:**

1. **Build feature dictionary** (`build_feature_dictionary.py`) — learns a
   sparse centroid dictionary from 2000 training episodes (~20 min, 1 GPU).

2. **Run eval jobs** (`eval_feature_dict.py`) — evaluates FD1–FD5 metrics
   across in-distribution and OOD conditions in parallel (7 GPUs, ~4 h each).
   - FD1 `centroid_recon_err`: centroid reconstruction error (proposed signal)
   - FD2 `activation_recon_err`: activation reconstruction error (baseline)
   - FD4 `centroid_goal_code_cos`: centroid–goal sparse code cosine (proposed)
   - FD5 `activation_goal_code_cos`: activation–goal cosine (baseline)

3. **Aggregate results** (`analyse_gap_results.py` / `analyse_gap_tworoom.py`) —
   computes AUC scores and prints the table.

**Ablation experiments:**

```bash
# W2 random-projection ablation (Tab. 2 footnote)
./run_rand_proj_ablation.sh
python analyse_rand_proj_ablation.py

# Multi-seed SAE training and aggregation (sae-cen and sae-act rows in Tab. 1)
./run_sae_multiseed.sh
python analyse_sae_results.py
```

> **Tip:** If you already have a `feature_dicts.pt` from a previous run of
> `build_feature_dictionary.py` and want to re-fit the SAE without re-running
> model forward passes, use `build_sae_from_existing.py`:
>
> ```bash
> python build_sae_from_existing.py --task pusht
> python build_sae_from_existing.py --task tworoom
> ```

**Extended experiments** (additional results added to the paper):

#### OOD Calibration Signal Analysis

Re-runs OOD evaluations with per-episode logging enabled (the original
`run_experiments.sh` OOD files have truncated `.log.json` stubs), then
analyses the per-episode c_cen and omp-cen distributions. Produces the
OOD stratification finding: Push-T low-confidence episodes have SR ≈ 3%
(c_cen acts as a goal-feasibility gate rather than a replanning trigger),
while TwoRoom low-confidence episodes retain SR ≈ 20% (adaptive replanning
benefit still holds).

```bash
# Re-run OOD with per-episode logging (~7 h per task on an A6000)
./run_ood_adaptive.sh pusht
./run_ood_adaptive.sh tworoom

# Analyse c_cen and omp-cen distributions (stratification results)
python analyse_ood_adaptive.py --task pusht
python analyse_ood_adaptive.py --task tworoom
```

#### Layer Selection for c_cen

Evaluates three layer-selection strategies (oracle, fixed heuristic, and
mean across layers) for the calibration signal c_cen. Key finding: L0
recovers oracle performance on Push-T (AUC within 0.001 of oracle), and L5
is oracle-optimal on TwoRoom consistently across all seeds — a practical
task-adaptive rule that requires no post-hoc tuning.

```bash
python analyse_calib_layer_selection.py
```

#### Reconstruction-Error Baseline

The FD1 (`centroid_recon_err`) and FD2 (`activation_recon_err`) fields
computed by `eval_feature_dict.py` implement VAE-style monitoring: OMP
sparse reconstruction error on the training dictionary. These are already
present in the `.txt` output files produced by `run_experiments.sh` and
can be extracted with `analyse_gap_results.py`. Across all conditions,
these signals achieve AUC 0.55–0.79, substantially below c_cen (0.88–0.92)
and omp-cen (0.96).

---

### Appendix B — Centroid Regularization during Training

**Directory:** `appendixB_straightening/`

Reproduces the temporal straightening results: curvature metrics and planning
success rates comparing baseline, `cos`, and `centcos_all` training variants.

```bash
cd appendixB_straightening
conda activate wmcentroids
export DATASET_DIR=/path/to/data
```

Set the checkpoint output directory in `conf/train.yaml` before training.

#### Point Maze (umaze)

```bash
# Train all three variants sequentially on a single GPU
bash train_point_maze.sh

# Evaluate geometry + planning success
bash eval_point_maze.sh
```

This trains and evaluates three variants:
- **baseline** — no straightening
- **cos** — curvature on predictor output embeddings
- **centcos_all** — curvature on unit-normalised Jacobian centroids (all FFN layers)

Evaluation outputs (in `logs/`):
- `autocorr.json` — centroid autocorrelation along trajectories
- `curvature.json` — latent trajectory curvature
- `predictor_mse.json` — predictor MSE to goal
- `rollout_mse.json` — autoregressive rollout MSE
- `plan_gd_*.log` — planning success rates

#### Push-T

```bash
bash train_pusht.sh
# then re-run eval_point_maze.sh with CKPT_ROOT pointing to pusht checkpoints
```

**Individual training variants** (override `training.straighten`):

```bash
# Baseline
python train.py --config-name train.yaml env=point_maze training.straighten=False

# Cosine curvature on output embeddings
python train.py --config-name train.yaml env=point_maze training.straighten=cos1e-1

# Centroid curvature (proposed)
python train.py --config-name train.yaml env=point_maze training.straighten=centcos_all1e-1
```

**Individual evaluation scripts:**

```bash
python eval_centroid_autocorr.py --checkpoints <ckpt1> <ckpt2> --dataset-path $DATASET_DIR/point_maze
python eval_curvature.py         --checkpoints <ckpt1> <ckpt2> --dataset-path $DATASET_DIR/point_maze
python eval_predictor_mse.py     --checkpoints <ckpt1> <ckpt2> --dataset-path $DATASET_DIR/point_maze
python eval_rollout_mse.py       --checkpoints <ckpt1> <ckpt2> --dataset-path $DATASET_DIR/point_maze
python plan.py --config-name plan_gd.yaml ckpt_base_path=<ckpt_dir> model_name=<name>
```

---

<!-- ## Citation

If you use this code, please cite:

```bibtex
@article{wmcentroids2026,
  title={Runtime Behavioral Monitoring of {JEPA} World Models via Centroids},
  author={},
  journal={},
  year={2026}
}
```

This repository also builds on the following works:

```bibtex
@article{maes_lelidec2026lewm,
  title={LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author={Maes, Lucas and Le Lidec, Quentin and Scieur, Damien and LeCun, Yann and Balestriero, Randall},
  journal={arXiv preprint arXiv:2603.19312},
  year={2026}
}

@article{wang2026temporal_straightening,
  title={Temporal Straightening for Latent Planning},
  author={Wang, Ying and Bounou, Oumayma and Zhou, Gaoyue and Balestriero, Randall and Rudner, Tim GJ and LeCun, Yann and Ren, Mengye},
  journal={arXiv preprint arXiv:2603.12231},
  year={2026}
}
``` -->
