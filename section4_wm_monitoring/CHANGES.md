# centroids_wm — Reviewer-Response Changes

Changes made to address weaknesses raised in the NeurIPS review.
Each section names the reviewer weakness, the file changed, and the exact
experiment command(s) needed to produce new results.

---

## W2 — OOD multi-seed (statistical rigor)

**Problem.** All OOD results (Table 1, Table 2) came from a single seed (seed 42),
making the fd4 vs fd5 margin of 0.008 AUC on Push-T statistically unreliable.

**Files changed.**
- `run_experiments.sh` — added Step 2b, which launches OOD jobs for seeds 40, 41,
  43, 44 after the main parallel block completes (GPUs 0–3 are free by then).
  Output files: `$STABLEWM_HOME/{pusht,tworoom}/gap_exp/ood_clean_s{40,41,43,44}.txt`
- `analyse_gap_results.py` — added **Gap-D** section that reads all five OOD seed
  files, computes mean ± std for every key AUC metric, and prints a fd4 vs fd5
  OOD comparison paragraph. Prints `FILE NOT FOUND` with an actionable message for
  any seed not yet run.

**New experiments to run.**

```bash
# Push-T OOD seeds 40, 41, 43, 44  (seed 42 already done)
export STABLEWM_HOME=/mnt/richb/tw78/outputs/cwms

for SEED in 40 41 43 44; do
  CUDA_VISIBLE_DEVICES=$((SEED % 4)) \
  .venv/bin/python eval_feature_dict.py \
    --config-name=pusht \
    policy=pusht/lewm solver=cem \
    seed=$SEED \
    "eval.goal_offset_steps=75" \
    "eval.eval_budget=100" \
    "output.filename=pusht/gap_exp/ood_clean_s${SEED}.txt" \
    > $STABLEWM_HOME/pusht/gap_exp/ood_clean_s${SEED}.run.log 2>&1 &
done
wait

# TwoRoom OOD seeds 40, 41, 43, 44
for SEED in 40 41 43 44; do
  CUDA_VISIBLE_DEVICES=$((SEED % 4)) \
  .venv/bin/python eval_feature_dict.py \
    --config-name=tworoom \
    policy=tworoom/lewm solver=cem \
    seed=$SEED \
    "eval.goal_offset_steps=75" \
    "eval.eval_budget=100" \
    "output.filename=tworoom/gap_exp/ood_clean_s${SEED}.txt" \
    > $STABLEWM_HOME/tworoom/gap_exp/ood_clean_s${SEED}.run.log 2>&1 &
done
wait
```

Or use the updated pipeline script, which now handles all 11 jobs automatically:

```bash
bash run_experiments.sh both
```

After jobs complete, re-run analysis to see the Gap-D table:

```bash
python analyse_gap_results.py     # Push-T (Gap-D at the bottom)
python analyse_gap_tworoom.py     # TwoRoom (Gap-D at the bottom)
```

**What to put in the paper.** Replace the single-seed OOD column in Table 1 with
`mean ± std` across five seeds. Update the fd4 vs fd5 OOD comparison sentences
with the new margins and p-values.

---

## W3 — Activation-based calibration analogue

**Problem.** The paper claims $c_\text{calib}$ "has no activation-based analogue."
The reviewer correctly notes that an analogue exists: compare the predictor's
output embedding prediction $\hat{z}_{t+1}$ against the encoder's realized
embedding $z_{t+1}$ at each receding step (cosine similarity, mean-pooled over
patches).

**File changed.**
- `eval_new_experiments.py`:
  - `ExtendedDiagnosticJEPA.__init__` — added `self._prev_pred_emb` dict.
  - `_log_step` — added **E5b** block after the existing E5 centroid calibration.
    Stores mean-pooled `pred_win[0, -1]` at each step; at the next step computes
    `cos(obs_win[0,-1], prev_pred_emb)` and writes it to
    `entry["calibration_act_cos"]`.
  - `_build_ext_arrays` — allocates `calib_act_cos` array (n_ep × max_steps) and
    fills it from the log.
  - `analyse_extended` — added **E5b** reporting section: AUC, Spearman rho,
    Pearson correlation with `calib_L0_cos`, and a direct AUC comparison line.

**New experiments to run.**

Re-run the in-distribution and OOD evaluations with the updated
`eval_new_experiments.py` (called internally by `eval_feature_dict.py`):

```bash
# Push-T in-distribution (5 seeds, to update Table 1 with calib_act column)
bash run_experiments.sh pusht

# Push-T OOD seed 42 (to check calib_act under distribution shift)
CUDA_VISIBLE_DEVICES=0 .venv/bin/python eval_feature_dict.py \
  --config-name=pusht policy=pusht/lewm solver=cem \
  seed=42 "eval.goal_offset_steps=75" "eval.eval_budget=100" \
  "output.filename=pusht/gap_exp/ood_clean_s42.txt"
```

**What to put in the paper.** Add a `calib_act` row to Table 1. If
`calib_act` AUC is lower than `calib_L0` in-distribution, the sentence
"$c_\text{calib}$ has no activation-based analogue" should be revised to
"the best activation-based analogue — step-wise embedding calibration — achieves
lower AUC (X.XXX vs X.XXX), suggesting the centroid formulation carries
complementary signal." If they are equivalent, acknowledge this directly.

---

## W5 — Mixed knowledge/behavior quadrant

**Problem.** Both axes of the failure attribution quadrant (Table 2) use centroid
cosines, making the "knowledge vs. behavior" labeling inconsistent with the paper's
own framing. A cleaner test uses an activation-based probe (fd5) for the encoder
axis (knowledge) and the centroid cosine for the predictor axis (behavior).

**File changed.**
- `eval_new_experiments.py` — added a **mixed K/B quadrant** block at the end of
  the E2 section. It:
  1. Finds the best single encoder layer for fd5 AUC (knowledge proxy).
  2. Splits episodes at the fd5 median (enc axis) and `pred_L0_cos` median
     (behavior axis).
  3. Prints a four-row SR table with the same structure as Table 2, labeled
     `knowledge_high/low × behavior_high/low`.

**New experiments to run.**

The mixed quadrant is computed automatically whenever `analyse_extended` is called.
Re-run any existing evaluation to see it:

```bash
# OOD seed 42 (most informative — low SR reveals the quadrant structure)
CUDA_VISIBLE_DEVICES=0 .venv/bin/python eval_feature_dict.py \
  --config-name=pusht policy=pusht/lewm solver=cem \
  seed=42 "eval.goal_offset_steps=75" "eval.eval_budget=100" \
  "output.filename=pusht/gap_exp/ood_clean_s42.txt"
```

Look for the section `Mixed K/B quadrant` in the output file or console log.

**What to put in the paper.** If the `knowledge_high / behavior_low` quadrant still
shows 0% SR, replace Table 2 with the mixed-axis version. This directly validates
the K/B decomposition rather than comparing two centroid signals. If the pattern
does not replicate, report both tables and discuss.

---

## Summary of new files and modified files

| File | Change type | Purpose |
|---|---|---|
| `run_experiments.sh` | Modified | Adds OOD seeds 40, 41, 43, 44 (Step 2b) |
| `eval_new_experiments.py` | Modified | Adds `calib_act_cos` (E5b) and mixed K/B quadrant (E2) |
| `analyse_gap_results.py` | Modified | Adds Gap-D OOD multi-seed aggregation |

No new dependencies; all changes use existing imports.
