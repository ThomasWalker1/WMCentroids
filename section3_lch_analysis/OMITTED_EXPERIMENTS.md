# Omitted Experiments

This directory retains only the three centroid experiments (Exp 1, 5, 6) that
appear in the paper.  The following additional experiments were developed and
run during the project but their code has been removed to keep the repository
focused.

---

## Exp 2: Multi-Episode Centroid Space

**What it tested:** Whether expert episodes of the same task activate the same
local experts (i.e., produce nearby centroids in a shared PCA space).

**Method:** For each encoder layer, centroids from multiple episodes were
concatenated and projected into a single 2-D shared PCA.  A
between/within-episode variance ratio (F-statistic analogue) quantified how
much episode-level clustering existed versus within-episode trajectory structure.

**Why omitted:** The results were inconclusive — while some layer-level
clustering was visible, it did not cleanly support or refute the LCH prediction
of shared local experts, and the metric was sensitive to the number of episodes
and episode length.  The finding was not strong enough to include in the paper.

**Outputs that were produced (available in `outputs/` if not cleared):**
```
outputs/exp2_multi_episode_<ENV>/
  layer_XX_shared_pca.pdf    # shared PCA scatter per selected layer
  summary.pdf                # between/within variance ratio per layer
  variance_table.csv         # numerical summary
```

---

## Exp 4: Counterfactual Action Centroids

**What it tested:** Whether the predictor's local expert (centroid) shifts when
the action is perturbed while the encoder embedding (state) is held fixed —
identifying which predictor layers are primary loci of action conditioning.

**Method:** For each frame, predictor centroids were computed under four action
conditions: the real action, a zero vector, the negated action, and several
random actions matched in scale.  The centroid shift
`‖c^(cond) − c^(real)‖₂` was measured per predictor layer.

**Why omitted:** The shifts were present but difficult to interpret cleanly: all
conditions (including zero-action) produced similar shifts in early layers,
suggesting the effect was driven by distributional mismatch rather than
action-conditional computation.  The experiment did not produce a result
compelling enough to include.

**Outputs that were produced (available in `outputs/` if not cleared):**
```
outputs/exp4_counterfactual_<ENV>_ep<EP>/
  centroids.pt            # centroid tensors per condition
  shift_per_layer.pdf     # mean shift per predictor layer
  shift_over_time.pdf     # shift over time for selected layers
  results.csv             # mean/std/max shift per (condition, pred_layer)
```

---

## Activation-Based Parallel Experiments (Exp 2 and Exp 4 only)

Note: activation baselines for **Exp 1 and Exp 5 are retained** in the repository
(see `run_exp1_activations.sh`, `run_exp5_activations.sh`, and
`experiments/exp1_alignment_activations.py`, `experiments/exp5_expert_vs_random_activations.py`)
because they serve as direct baselines in the paper.

The activation-based variants of **Exp 2 and Exp 4** were also run but have been
removed because their associated centroid experiments were also omitted (see above).

**Scripts that were removed:**
- `run_exp2_activations.sh`, `run_exp4_activations.sh`
- `all_experiments_activations.sh`
- `EXPERIMENTS_ACTIVATIONS.md`
- `experiments/exp2_multi_episode_activations.py`
- `experiments/exp4_counterfactual_activations.py`
