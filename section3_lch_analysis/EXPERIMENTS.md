# LCH Centroid Experiments — World Models

Three experiments that probe the trajectory of LCH centroids in the LeWorldModel
ViT encoder and AR predictor.  Each experiment has a self-contained Python script
in `experiments/` and a corresponding shell script in the root directory.

---

## Background

The **Linear Centroids Hypothesis (LCH)** identifies the *centroid* of a DN
sub-component at input **x** — the row-sum of the sub-component's input-output
Jacobian — as the fundamental unit of feature representation.  The centroid
encodes which *local expert* the network is using for that input, making it
mapping-aware by construction.

In a world model, the encoder maps pixel frames to latent embeddings and the
predictor propagates those embeddings forward in time conditioned on actions.
Applying LCH to both sub-components raises concrete questions:

| Question | Experiment |
|---|---|
| Do predictor centroids predict encoder centroids at t+1? | [Exp 1](#exp-1-encoder--predictor-centroid-alignment) |
| Do expert trajectories form more linear centroid paths than random ones? | [Exp 5](#exp-5-expert-vs-frame-shuffled-centroid-structure) |
| What does the encoder "look at" in pixel space, per the LCH? | [Exp 6](#exp-6-pixel-space-local-centroid-saliency) |

---

## Quick Start

All shell scripts share the same environment and write results to `outputs/`:

```bash
ENV=pusht          # pusht | cube | tworooms | reacher
STABLEWM_HOME=/mnt/richb/tw78/outputs/centroids_wm

./run_exp1.sh $ENV 0 1 2           # alignment, episodes 0–2
./run_exp5.sh $ENV 0 1 2 3 4       # expert vs. shuffled, 5 episodes
./run_exp6.sh $ENV 0 --animate     # pixel saliency + video, episode 0
```

---

## Exp 1: Encoder ↔ Predictor Centroid Alignment

**Script:** `experiments/exp1_alignment.py`  
**Runner:** `run_exp1.sh [ENV] [EPISODES...] [EXTRA_ARGS...]`

### Hypothesis

If the world model has learned a faithful latent dynamics model, the predictor's
local expert at time *t* (encoded in its centroid) should predict the encoder's
local expert at the *next frame* (t+1).  This is a direct test of whether the
predictor's internal geometry is consistent with the encoder's.

### Method

For each pair of (predictor layer *m*, encoder layer *l*):

1. Build the shifted dataset:  
   **X** = `pred_centroids[0:T-1, m, :]`  
   **Y** = `enc_centroids[1:T, l, :]`

2. PCA-compress both sides to `--n-pca` (default 32) components.

3. Fit **RidgeCV** from X_pca → each Y_pca component with cross-validation
   (`--cv` folds, default 5).

4. Report **weighted R²**, where weights are the explained-variance ratios of
   Y_pca — so alignment is measured in the directions where the encoder varies
   most.

5. Repeat with time-shuffled X to establish the null R² (chance level).

### Outputs

```
outputs/exp1_alignment_<ENV>/
  r2_heatmap.pdf           # (enc_layers × pred_layers) R² colour map
  r2_best_pred_layer.pdf   # best pred-layer R² per encoder layer vs. null
  results.csv              # full numerical table
```

### Interpretation

- **High R² concentrated in late encoder layers** → the predictor has learned
  high-level semantic dynamics.
- **High R² only in early encoder layers** → the predictor tracks low-level
  motion but not semantic structure.
- **R² ≈ null throughout** → predictor and encoder centroid spaces are
  geometrically unrelated (the JEPA training objective did not align them).

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--n-pca` | 32 | PCA components per side |
| `--cv` | 5 | Cross-validation folds |
| `--enc-layers` | all | Encoder layers to evaluate |
| `--pred-layers` | all | Predictor layers to evaluate |
| `--fmt` | pdf | Output figure format |

---

## Exp 5: Expert vs. Frame-Shuffled Centroid Structure

**Script:** `experiments/exp5_expert_vs_random.py`  
**Runner:** `run_exp5.sh [ENV] [EPISODES...] [EXTRA_ARGS...]`

### Hypothesis

The LCH predicts that expert trajectories — which follow task-relevant regions
of input space in a causally structured order — produce *more linearly organised*
centroid paths than temporally incoherent (shuffled) trajectories.

Frame-shuffling is used as a null model: it preserves the marginal distribution
of centroids (same local experts are visited) while destroying causal structure.
Any geometric difference is therefore attributable to the sequential nature of
expert behaviour, not to the set of states visited.

### Method

For each episode and each encoder layer:

1. Compute five path-geometry metrics on the **expert** centroid sequence.
2. Randomly permute the frame indices and recompute on the **shuffled** sequence.
3. Report mean ± std across episodes.

**Metrics:**

| Metric | Higher expert → | Interpretation |
|---|---|---|
| `pca_var12` | ↑ | More variance explained by 2 PCs → more linear |
| `straightness` | ↑ | end-to-end / path-length → more directed |
| `autocorr` | ↑ | Lag-1 autocorrelation of step norms → smoother velocity |
| `pca_entropy` | ↓ | Spectrum entropy → more concentrated (linear) |

### Outputs

```
outputs/exp5_expert_vs_random_<ENV>/
  metrics_per_layer.pdf              # 4 metric panels, expert vs. shuffled bars
  pca_comparison_layer_XX.pdf        # side-by-side PCA scatters per layer
  results.csv                        # full numerical table
```

### Interpretation

- **Expert > shuffled on all metrics at all layers** → the encoder's local
  experts are traversed in a geometrically structured (quasi-linear) order
  during expert behaviour, consistent with the LCH.
- **Effect concentrated in late layers** → high-level features show structured
  dynamics; low-level texture features are visited more randomly.
- **No difference** → the centroid trajectory is path-independent; the world
  model does not organise local experts along the task direction.

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--layers` | 6 evenly spaced | Encoder layers to analyse |
| `--pca-layers` | first selected | Layers for PCA comparison plot |
| `--seed` | 0 | Random seed for shuffling |
| `--fmt` | pdf | Output figure format |

---

## Exp 6: Pixel-Space Local Centroid (Saliency Maps)

**Script:** `experiments/exp6_pixel_saliency.py`  
**Runner:** `run_exp6.sh [ENV] [EPISODE] [EXTRA_ARGS...]`

### Hypothesis

Per the LCH, the centroid of the full encoder at input **x** in pixel space is:

$$c_\text{pixel}(\mathbf{x}) \;=\; \nabla_{\mathbf{x}} \sum_d \left[f_\text{enc}(\mathbf{x})\right]_d$$

This is the gradient of the sum (equivalently, L1 norm) of the CLS output with
respect to the pixel input.  Unlike standard gradient saliency, this is the
centroid of the sub-component from pixels to the final CLS embedding — it is
*mapping-aware* (tied to what the encoder actually uses for its output) and
*not* the gradient of a scalar class score.

The **local centroid** (analogous to SmoothGrad) averages this over *N* noisy
copies of the input, suppressing high-frequency gradient noise:

$$c_\text{local}(\mathbf{x}) \;=\; \mathbb{E}_{\varepsilon \sim \mathcal{N}(0, \sigma^2)}\!\left[\nabla_{\mathbf{x}} \sum_d f_\text{enc}(\mathbf{x} + \varepsilon)_d\right]$$

The resulting map should highlight the pixels that drive the encoder's local
expert selection — for a visual world model this should be the agent and the
objects it interacts with.

### Method

For each sampled frame *t*:

1. **Raw centroid saliency** — one backward pass through the ViT encoder;
   L2 norm of the gradient across colour channels → (H, W) map.
2. **Local centroid saliency** — `--n-smooth` noisy forward-backward passes,
   gradients averaged before computing L2 norm.
3. Save a 3-panel figure: `[input | raw saliency | local saliency]`.
4. Optionally produce an animation over all sampled frames.

### Outputs

```
outputs/exp6_pixel_saliency_<ENV>_ep<EP>/
  saliency/
    frame_XXXX.pdf         # 3-panel figure per sampled frame
  saliency.pt              # (N_frames, H, W) raw saliency tensors
  saliency_video.mp4/.gif  # animation (if --animate)
```

### Interpretation

- **Saliency highlights agent and manipulated object** → the encoder's
  input-output map is dominated by task-relevant pixel regions; LCH
  provides a grounded, non-class-conditional saliency for world models.
- **Local centroid sharper than raw centroid** → the SmoothGrad averaging
  successfully suppresses gradient noise; the local expert is consistently
  responding to the same spatial features across nearby inputs.
- **Saliency on background / uninformative regions** → the encoder may be
  using spurious features; compare against the adversarially-trained
  analogue (Figure 2 of the LCH paper).

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--n-frames` | 20 | Frames sampled uniformly from the trajectory |
| `--frame-indices` | — | Explicit frame indices (overrides `--n-frames`) |
| `--n-smooth` | 20 | Noisy samples for local centroid |
| `--noise-std` | 0.15 | Noise std as fraction of [0,1] pixel range |
| `--cmap` | hot | Matplotlib colormap for saliency |
| `--animate` | off | Produce animation over sampled frames |
| `--anim-fmt` | mp4 | Animation format (mp4 or gif) |
| `--fps` | 8 | Animation frames per second |
| `--fmt` | pdf | Static figure format |

---

## Activation Baselines (Exp 1 and Exp 5)

For Exp 1 and Exp 5, activation-based baselines are provided that use the raw
MLP-block input activations (CLS-token for the encoder, last-token for the
predictor) in place of LCH centroids.  The same analysis pipelines are applied
so results are directly comparable.

```bash
./run_exp1_activations.sh $ENV 0 1 2      # activation alignment, episodes 0–2
./run_exp5_activations.sh $ENV 0 1 2 3 4  # activation path structure, 5 episodes
```

Outputs go to `outputs/exp1_alignment_activations_<ENV>/` and
`outputs/exp5_expert_vs_random_activations_<ENV>/` with the same file structure
as the centroid variants.

---

## File Map

```
centroids_wm/
├── compute_centroids.py            # hook + CLI for computing encoder/predictor centroids
├── compute_activations.py          # hook + CLI for computing MLP-block activations (baseline)
├── analyze_centroids.py            # static + animated visualisations for a single run
├── run_centroids.sh                # download + compute centroids for one episode
├── run_exp1.sh                     # → experiments/exp1_alignment.py
├── run_exp1_activations.sh         # → experiments/exp1_alignment_activations.py
├── run_exp5.sh                     # → experiments/exp5_expert_vs_random.py
├── run_exp5_activations.sh         # → experiments/exp5_expert_vs_random_activations.py
├── run_exp6.sh                     # → experiments/exp6_pixel_saliency.py
├── all_experiments.sh              # run all three centroid experiments
└── experiments/
    ├── exp1_alignment.py
    ├── exp1_alignment_activations.py
    ├── exp5_expert_vs_random.py
    ├── exp5_expert_vs_random_activations.py
    └── exp6_pixel_saliency.py
```

## Dependencies

All experiments use the same `.venv` as `run_centroids.sh`.  Additional packages
required (install if not already present):

```bash
pip install scikit-learn pandas
```

Exp 6 animations additionally require either `ffmpeg` (for .mp4) or `pillow`
(for .gif fallback).
