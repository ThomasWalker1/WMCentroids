# centroids_straightening — Reviewer-Response Changes

Changes made to address weaknesses raised in the NeurIPS review.
Each section names the weakness, the file(s) changed, and the exact
commands needed to produce updated results.

---

## §5 stats — Uncertainty quantification (n=5 → n=20, add ± std)

**Problem.** Table 3 in the paper reports curvature and rollout metrics from only
5 episodes with no uncertainty estimates. The reviewer notes this is insufficient
to draw action-guiding conclusions.

**Files changed.**

`eval_rollout_mse.py`:
- `evaluate_checkpoint_rollout` now computes `std_final_mse` and `std_auc_mse`
  alongside the means and includes them in the returned dict and JSON output.
- `print_results_table` now displays `mean ± std` for both metrics.

`eval_curvature.py`:
- `evaluate_curvature` now computes `std_curvature` for both `pred_out` and
  `centroid` spaces and includes a `std_curvature` key in the returned dict.
- Summary table now displays `mean ± std` for each space.

`eval_point_maze.sh`:
- Default `N_EPISODES` raised from 5 to 20.
- Checkpoint discovery reduced to the three reported variants (`baseline`, `cos`,
  `centcos`); the four dropped variants (`goal`, `cross`, `norm`) are no longer
  evaluated.

**New experiments to run.**

Delete the existing cached JSON logs and re-run all evaluations at n=20:

```bash
export DATASET_DIR=/path/to/data
rm -f logs/rollout_mse.json logs/curvature.json logs/noise_robustness.json \
      logs/autocorr.json logs/predictor_mse.json

bash eval_point_maze.sh
```

This overwrites all five JSON files. The updated `rollout_mse.json` and
`curvature.json` will include `std_*` fields alongside the existing `mean_*`
fields; the noise robustness JSON format is unchanged (already used n=20).

**What to put in the paper.** Update Table 3 to add `± std` columns for
`κ_out`, `κ_cent`, Rollout AUC, and Final MSE. The n=5 → n=20 increase will
also tighten the estimates; re-verify that the decoupling pattern holds
(cos reduces κ_out but not κ_cent, centcos does the reverse).

---

## §5 stats — Planning success rate

**Problem.** Table 3 reports rollout MSE, not planning success rate. The reviewer
notes that MSE is not directly tied to planning performance, and asks for SR to
connect §5 to the §4 results.

**File changed.**

`eval_point_maze.sh`:
- Added a `plan.py` loop at the end of the script. After all offline evaluations
  complete, it calls `plan.py --config-name plan_gd.yaml` for each of the three
  variants, writing logs to `logs/plan_gd_{baseline,cos,centcos}.log`.
- Failures are reported as `[WARN]` rather than hard exits so the rest of the
  evaluation still completes if the environment is unavailable.

**New experiments to run.**

```bash
export DATASET_DIR=/path/to/data
bash eval_point_maze.sh
```

The planning evaluation runs automatically at the end. To run it in isolation:

```bash
PYTHON=/home/tw78/miniconda3/envs/ts/bin/python
CKPT_ROOT=checkpoints/test

for VARIANT in baseline cos centcos; do
  CKPT_DIR=$(find "${CKPT_ROOT}" -maxdepth 1 -type d -name "*${VARIANT}*" | head -n1)
  CUDA_VISIBLE_DEVICES=0 $PYTHON plan.py \
    --config-name plan_gd.yaml \
    ckpt_base_path="${CKPT_DIR}" \
    model_name="${VARIANT}" \
    2>&1 | tee "logs/plan_gd_${VARIANT}.log"
done
```

**What to put in the paper.** Add a `Plan SR (%)` column to Table 3. If cos and
centcos both improve over baseline, this converts the §5 result from a geometry
curiosity into a planning-relevant finding directly comparable to §4.

---

## W7 — PushT training experiments (architecture generalization)

**Problem.** All §5 training experiments use Point Maze (U-Maze). The reviewer
flags an architectural mismatch between §5 (DINOv2-small + ViTPredictor) and
§4 (LeWorldModel). Training on PushT — the same environment used in §4 —
would let §4 and §5 results be compared directly and test whether the geometry
decoupling generalises beyond Point Maze.

**New file.**

`train_pusht.sh` — trains the three reported variants (`baseline`, `cos`, `centcos`)
on PushT using `env=pusht`. Checkpoints are saved to `checkpoints/pusht/`.
Training logs go to `logs/train_pusht_{variant}.log`.

**New experiments to run.**

```bash
export DATASET_DIR=/path/to/data
bash train_pusht.sh          # ~3 × training time of Point Maze
```

After training completes, evaluate geometry and planning SR:

```bash
# Geometry evaluation (curvature, rollout MSE) on PushT
CKPT_ROOT=checkpoints/pusht N_EPISODES=20 \
  bash eval_point_maze.sh    # reuses eval scripts; dataset env var covers pusht too

# Or run plan.py directly on PushT checkpoints
PYTHON=/home/tw78/miniconda3/envs/ts/bin/python
for VARIANT in baseline cos centcos; do
  CKPT_DIR=$(find checkpoints/pusht -maxdepth 1 -type d -name "*${VARIANT}*" | head -n1)
  CUDA_VISIBLE_DEVICES=0 $PYTHON plan.py \
    --config-name plan_cem.yaml \
    ckpt_base_path="${CKPT_DIR}" \
    model_name="${VARIANT}" \
    2>&1 | tee "logs/plan_cem_pusht_${VARIANT}.log"
done
```

Note: PushT training uses `objective.alpha=1` per the README.
Add `objective.alpha=1` to the plan.py call if needed.

**What to put in the paper.** If the decoupling pattern (cos reduces κ_out,
centcos reduces κ_cent, neither cross-propagates) holds on PushT, add a sentence
noting replication on the contact-rich manipulation task. Add a PushT column to
Table 3. The architectural-mismatch limitation in the Discussion can then be
softened or removed.

---

## Summary of new and modified files

| File | Change type | Purpose |
|---|---|---|
| `eval_rollout_mse.py` | Modified | Adds `std_final_mse`, `std_auc_mse` to output |
| `eval_curvature.py` | Modified | Adds `std_curvature` to output; ± display in summary |
| `eval_point_maze.sh` | Modified | N_EPISODES 5→20; 3 variants only; adds plan.py block |
| `train_pusht.sh` | New | Trains baseline/cos/centcos on PushT |

No new Python dependencies.

## Suggested experiment order

1. `bash eval_point_maze.sh` — re-run offline evals at n=20 with std (**fast, ~1 GPU-hour**).
2. `bash eval_point_maze.sh` after adding plan.py env check — get Point Maze planning SR (**~30 min**).
3. OOD multi-seed in `centroids_wm` — 8 new eval jobs for Push-T and TwoRoom (**~8 GPU-hours**).
4. `bash train_pusht.sh` — PushT training + eval for architecture generalization (**~12 GPU-hours**).
