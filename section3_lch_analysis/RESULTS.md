# LCH Centroid Experiments — Results & Interventions

Experiments run on the LeWorldModel ViT encoder (12-layer, small) and AR predictor
(6-layer ConditionalBlock transformer) on the **PushT** environment, episode 0
(encoder centroids) and episodes 0–4 (multi-episode experiments).

---

## Experiment 1 — Encoder ↔ Predictor Centroid Alignment

### Setup

For each (predictor layer *m*, encoder layer *l*) pair, a ridge regression is fit
from `pred_centroid[t, m, :]` → `enc_centroid[t+1, l, :]` using 5-fold CV on
32-dimensional PCA compressions of both sides.  A time-shuffled null establishes
chance level.

### Results

| Encoder layer | Best R² | Best pred layer | Null R² |
|:---:|:---:|:---:|:---:|
| 0 | 0.838 | 5 | −0.018 |
| 3 | 0.939 | 5 | −0.021 |
| 6 | 0.965 | 5 | −0.018 |
| 9 | 0.983 | 0 | −0.017 |
| 11 | 0.990 | 0 | −0.016 |

R² increases monotonically from 0.84 at the first encoder layer to 0.99 at the
last, with the null consistently near zero.  Two secondary findings:

- **Predictor layer barely matters.**  The R² spread across pred layers 0–5 is
  less than 0.02 at any encoder layer, indicating that the predictor centroid
  space encodes the same information at all depths.
- **Best pred layer flips at deep encoder layers.**  Pred layer 5 (last) is
  optimal for enc layers 0–8; pred layer 0 (first) is marginally better for enc
  layers 9–11 (difference < 0.001 R²).  This hints that the predictor's final
  layer centroid is most aligned with mid-encoder features, while its first-layer
  centroid best captures the structure that eventually becomes the deepest encoder
  features.

### Interpretation

The predictor has learned a centroid geometry that is nearly perfectly linearly
consistent with the encoder's next-frame geometry — without being explicitly
trained to do so.  An R² of 0.99 at the last encoder layer means the predictor
essentially knows which local expert the encoder will employ on the next frame.

---

## Experiment 2 — Multi-Episode Centroid Space

### Setup

Centroids from five expert episodes are concatenated and projected into a shared
2-D PCA basis per encoder layer.  The between/within variance ratio (analogous to
an F-statistic) measures whether episodes occupy distinct regions or share the
same centroid manifold.

### Results

| Layer | Between/within ratio | PC1+PC2 EVR | Cross-ep dist | Within-ep step dist |
|:---:|:---:|:---:|:---:|:---:|
| 0 | 3.0 × 10⁻⁴ | 0.612 | 0.433 | 0.079 |
| 4 | 1.6 × 10⁻⁵ | 0.719 | 0.213 | 0.014 |
| 8 | 1.9 × 10⁻⁵ | 0.741 | 0.550 | 0.028 |
| 11 | 7.0 × 10⁻⁶ | 0.732 | 1.224 | 0.071 |

All between/within ratios are effectively zero, meaning **no episode claims a
distinct region of centroid space**.  Every episode traverses the full centroid
manifold.  Within-episode step distances (0.014–0.079) are an order of magnitude
smaller than cross-episode pairwise distances (0.16–1.22), confirming smooth
within-episode dynamics on a large shared manifold.

PC1+PC2 explained variance peaks at layers 4–8 (~72–74%), indicating the centroid
space is most compactly two-dimensional at mid-depth — the layers where
task-relevant geometry is most concentrated.

### Interpretation

The encoder's centroid space is a shared task-feature atlas across episodes.
Different expert rollouts move through the same manifold, providing strong
evidence that centroids represent features in the LCH sense rather than
episode-specific encoding artefacts.

---

## Experiment 4 — Counterfactual Action Centroids

### Setup

For each frame *t*, predictor centroids are computed under four action conditions:
real, zero, negated (−*a_t*), and three independent random actions scaled to the
same norm as *a_t*.  Centroid shift is `||c_counterfactual − c_real||₂` per
predictor layer.

### Results

| Condition | Layer 0 | Layer 3 | Layer 4 (peak) | Layer 5 |
|:---:|:---:|:---:|:---:|:---:|
| zero | 0.214 | 0.399 | **0.454** | 0.368 |
| negated | 0.412 | 0.749 | **0.770** | 0.661 |
| random (avg) | 0.221 | 0.399 | **0.447** | 0.373 |

Three findings:

1. **Predictor layer 4 (penultimate) is universally the most action-sensitive
   layer** across all five conditions.  This robustly identifies it as the
   primary locus of action-conditional computation.  Layer 5 shows slightly
   less shift, suggesting it partially re-integrates action back into the state
   embedding.

2. **Negated ≈ 2× zero ≈ 2× random at every layer** (ratio ~1.93–1.94× on
   average).  Negated is the maximum perturbation in the direction of −*a_t*, so
   it produces the largest displacement.  The fact that zero and random
   perturbations cause equal shifts means the predictor responds to action
   *displacement from the true action* — it is sensitive to action direction, not
   just action presence.

3. **Layer 0 is the least action-sensitive** (shift = 0.21 for zero/random).
   The first predictor layer acts primarily as a state processor; action
   conditioning accumulates with depth.

### Interpretation

Action conditioning is structurally localised to a specific architectural
location (layer 4).  This would be invisible to activation-based interpretability
methods and directly suggests a targeted architectural intervention.

---

## Experiment 5 — Expert vs. Frame-Shuffled Centroid Structure

### Setup

Each expert centroid trajectory is compared to a version with randomly permuted
frame indices (same set of local experts visited, temporal structure destroyed).
Five path-geometry metrics are computed per layer across five episodes.
Ordering-invariant metrics (PCA variance, spectral entropy) serve as internal
validity checks.

### Results

| Layer | Expert autocorr | Shuffled autocorr | Expert straightness | Shuffled straightness | Expert path length | Shuffled path length |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0 | **0.791** | 0.074 | **0.043** | 0.011 | 17.8 | 63.1 |
| 2 | **0.859** | 0.334 | **0.120** | 0.007 | 5.8 | 23.8 |
| 6 | **0.887** | 0.209 | **0.099** | 0.009 | 6.2 | 39.1 |
| 11 | **0.746** | 0.037 | **0.118** | 0.008 | 16.7 | 172.0 |

The ordering-invariant metrics (pca_var12, pca_entropy) are identical to
floating-point precision between expert and shuffled — a correct internal
validity check confirming the implementation is sound.

Path-ordering-sensitive metrics tell a consistent story across all six layers:

- **Path length:** expert is 3–11× shorter.  Layer 11 is most extreme: expert
  path = 16.7, shuffled = 172.  The expert visits the same local experts in a
  dramatically more efficient trajectory.
- **Straightness:** expert is 4–17× more directed.  The expert moves consistently
  toward its goal in centroid space rather than wandering.
- **Autocorrelation:** the clearest signal.  Expert = 0.75–0.89, shuffled =
  0.04–0.33.  The expert's velocity through centroid space is highly consistent
  frame-to-frame.  Layer 11 is slightly lower (0.75) than mid-layers (0.87–0.89),
  suggesting the deepest encoder layer encodes some discrete state transitions
  (contact, goal proximity) that produce sharper centroid jumps.

### Interpretation

Expert behaviour traverses centroid space along highly directed, smooth paths.
The ~10× autocorrelation advantage over shuffled trajectories is strong evidence
that centroid space encodes behaviourally-relevant temporal structure, consistent
with the LCH prediction that expert behaviour engages local experts in a directed,
causal sequence.

---

## Experiment 6 — Pixel-Space Local Centroid Saliency

### Setup

The pixel-space centroid is `∇_x sum(encoder_CLS(x))` — the gradient of the
encoder's CLS output sum with respect to the pixel input.  The local centroid
(SmoothGrad analogue) averages this over 20 noisy copies of each frame
(noise std = 15% of the [0,1] pixel range).  20 frames sampled uniformly from
the episode.

### Results

| | Mean intensity | Frac > 0.5 | Top-10% pixel share | CoM (x, y) |
|:---:|:---:|:---:|:---:|:---:|
| Raw centroid | 0.0195 | 0.22% | **76.7%** | (0.380 ± 0.031, 0.613 ± 0.039) |
| Local centroid | 0.0231 | 0.29% | **63.4%** | (0.415 ± 0.022, 0.583 ± 0.037) |

The saliency is highly concentrated: 10% of pixels account for 76.7% of raw
saliency mass.  The local centroid is more distributed (63.4%), as expected from
SmoothGrad averaging.

The centre-of-mass is remarkably consistent across frames — CoM_x = 0.38 ± 0.03,
CoM_y = 0.61 ± 0.04 (y=0 = top of frame).  In PushT, the T-block being pushed
typically occupies the lower-left region of the frame, placing the saliency focus
directly on the manipulated object.  The local centroid CoM shifts slightly toward
centre (x: 0.380 → 0.415, y: 0.613 → 0.583), as averaging over a noisy
neighbourhood broadens the focus from a single pixel cluster to the surrounding
region.

### Interpretation

The encoder's pixel-space centroid acts as a mapping-aware saliency map that
consistently highlights the region containing the manipulated object.  Unlike
class-conditional gradient saliency, this is grounded in the encoder's actual
input-output map — it reflects what the encoder uses to determine its local
expert, not what maximally activates a particular output neuron.

---

## Suggested Interventions

The four experiments point to a common theme: the centroid is a more semantically
grounded coordinate than the embedding.  The JEPA embedding is trained to be
predictable; the centroid is the Jacobian of the encoder's local mapping and
therefore encodes *what the encoder is doing* rather than *where the input lands
in latent space*.  All interventions below exploit this property.

---

### Training Interventions

**1. Centroid alignment auxiliary loss** *(motivated by Exp 1)*

The R² = 0.99 alignment emerged without being trained for.  Making it explicit:

```
L_centroid = || c_enc(frame_{t+1}) − c_pred(predictor at t) ||²
```

adds a direct geometric contract between the two sub-components.  The embedding
MSE objective is blind to how local experts are organised — two embeddings can be
close in Euclidean space while activating completely different local experts.  A
centroid loss penalises exactly that discrepancy.  The most interesting test is
whether this loss improves sample efficiency or out-of-distribution generalisation
on rollouts where the embedding loss remains low while centroid alignment degrades.

**2. Centroid trajectory smoothness regulariser** *(motivated by Exp 5)*

Expert autocorrelation (0.79–0.89) vs. shuffled (0.04–0.33) is the sharpest
result in the experiments.  The encoder has spontaneously organised centroid space
so that expert behaviour traverses it smoothly.  This could be made an explicit
prior:

```
L_smooth = || Δc_t − Δc_{t-1} ||²     (centroid velocity in encoder space)
```

applied over training trajectories.  Unlike embedding-magnitude regularisers,
this targets the geometry of the partition directly — biasing the encoder toward
representations where causal, sequential behaviour corresponds to smooth
local-expert transitions.

**3. Action-layer concentration in the predictor architecture** *(motivated by Exp 4)*

The penultimate predictor layer (layer 4 of 6) consistently accounts for the
majority of action-induced centroid shift; layers 0–2 are comparatively
insensitive.  The current architecture applies AdaLN-zero conditioning uniformly
at every layer, which is wasteful.  Concentrating action conditioning at layers
3–5 and replacing earlier layers with standard (non-conditional) attention blocks
would reduce parameters and remove conditioning noise from the layers that handle
pure state geometry.

**4. Hard-positive mining from the shared centroid atlas** *(motivated by Exp 2)*

The between/within ratio of ~10⁻⁵ means centroids are episode-invariant: a frame
from episode 0 and a frame from episode 3 that share the same centroid (within
some ε) are visiting the same local expert regardless of context.  This gives a
principled definition of a hard positive pair for contrastive or self-supervised
training — two frames that look different but activate the same local expert.
Centroid nearest-neighbour lookup over a training buffer could provide a richer
curriculum than frame-index-based positive sampling.

---

### Planning Interventions

**5. Planning in centroid space** *(motivated by Exp 1 + Exp 5)*

Standard JEPA planning (MPPI, CEM) minimises MSE between predicted and goal
embeddings.  Centroid space has two properties that make it preferable as a
planning space: it is nearly perfectly predictable from the predictor (R² = 0.99,
Exp 1) and expert trajectories through it are nearly straight (straightness 0.10–
0.12, Exp 5).  Replacing the planning objective with:

```
minimize  || c_enc(goal_frame) − c_pred(last predicted frame) ||²
```

has a theoretical advantage over embedding MSE: the goal centroid is a summary of
the encoder's local mapping at the goal state, not an arbitrary coordinate in
latent space.  It should be less sensitive to representation collapse or small
embedding rotations that do not change the model's behaviour.

**6. Centroid-space subgoal generation** *(motivated by Exp 2 + Exp 5)*

The centroid manifold is shared across episodes (Exp 2) and expert paths through
it are nearly straight (Exp 5).  Linear interpolation between the current centroid
and the goal centroid therefore traces a sequence of intermediate local experts
that are geometrically plausible and correspond to states the encoder has already
learned to recognise.  This suggests a subgoal-conditioned planning scheme:
interpolate *k* waypoints in centroid space and plan each sub-segment
independently.  This avoids the common failure mode of embedding-space subgoal
generation, where interpolated points may correspond to no real input.

**7. Centroid shift as action attribution during rollout** *(motivated by Exp 4)*

The layer-4 centroid shift provides a per-action attribution score at inference
time — not as part of the planning objective, but as a filtering signal.  Actions
that produce near-zero centroid shift (approaching the zero-action baseline of
~0.21) are not meaningfully different from inaction in terms of local-expert
selection.  During MPC, this score could prune the action candidate budget by
discarding candidates the predictor treats as equivalent to doing nothing,
concentrating samples on consequential actions.

**8. Centroid saliency for robust goal specification** *(motivated by Exp 6)*

The pixel-space centroid (CoM consistently at ~(0.38, 0.61), tracking the pusher)
identifies which image regions drive local-expert selection.  If the goal image
contains distractors or background variation, centroid saliency provides a natural
mask: only the high-saliency region of the goal frame should contribute to the
goal centroid.  This would make the planning target more robust to visual
variation that the encoder ignores.

---

## Summary Table

| Exp | Key finding | Training intervention | Planning intervention |
|---|---|---|---|
| 1 — Alignment | R² → 0.99, monotone with depth | Centroid alignment auxiliary loss | Plan in centroid space |
| 2 — Multi-episode | Between/within ratio → 0 (shared atlas) | Hard-positive mining via centroid NN | Centroid-space subgoal interpolation |
| 4 — Counterfactual | Peak shift at layer 4; negated = 2× random | Concentrate action conditioning at layers 3–5 | Centroid shift as action attribution / pruning |
| 5 — Expert vs. shuffled | Autocorr 0.87 expert vs. 0.10 shuffled | Centroid trajectory smoothness regulariser | Centroid-space subgoal interpolation |
| 6 — Pixel saliency | CoM stable at pusher location; top-10% pixels hold 77% of mass | Saliency-masked data augmentation | Centroid saliency for robust goal specification |
