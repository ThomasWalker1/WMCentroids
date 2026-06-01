# Planning success rate — experiment plan

Goal: get open-loop GD and MPC success rates for baseline, cos, and centcos on
Point Maze, then add them to the `sec:training` appendix in `main.tex`.

---

## Setup

```bash
export DATASET_DIR=/path/to/data
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/tw78/.mujoco/mujoco210/bin:/usr/lib/nvidia
PYTHON=/home/tw78/miniconda3/envs/ts/bin/python
CKPT_ROOT=checkpoints/test
```

The three checkpoint directories are named with `False`, `_cos1e-1_`, and
`_centcos_all1e-1_` in their path. The find pattern in `eval_point_maze.sh`
already locates them correctly.

---

## Commands

### Open-loop GD

Already wired into `eval_point_maze.sh`. To run in isolation:

```bash
for VARIANT in baseline cos centcos; do
  case $VARIANT in
    baseline) PAT="False" ;;
    cos)      PAT="_cos1e-1_" ;;
    centcos)  PAT="e_centcos_all1e-1" ;;
  esac
  CKPT=$(find $CKPT_ROOT -maxdepth 1 -type d -name "*${PAT}*" | head -n1)
  CUDA_VISIBLE_DEVICES=0 $PYTHON plan.py \
    --config-name plan_gd.yaml \
    ckpt_base_path="$CKPT" model_name="$VARIANT" \
    2>&1 | tee logs/plan_gd_${VARIANT}.log
done
```

### MPC (GD sub-planner)

```bash
for VARIANT in baseline cos centcos; do
  case $VARIANT in
    baseline) PAT="False" ;;
    cos)      PAT="_cos1e-1_" ;;
    centcos)  PAT="e_centcos_all1e-1" ;;
  esac
  CKPT=$(find $CKPT_ROOT -maxdepth 1 -type d -name "*${PAT}*" | head -n1)
  CUDA_VISIBLE_DEVICES=0 $PYTHON plan.py \
    --config-name plan_gd_mpc.yaml \
    ckpt_base_path="$CKPT" model_name="$VARIANT" \
    2>&1 | tee logs/plan_mpc_${VARIANT}.log
done
```

Both configs use `n_evals=50`, `goal_H=25`, `seed=100`. For multi-seed
estimates run with `seed=100 seed=200 seed=300` and average.

---

## Reading the results

Each log ends with a success rate summary. Extract with:

```bash
grep -E "success|SR" logs/plan_gd_*.log logs/plan_mpc_*.log
```

---

## How the numbers go into main.tex

The `sec:training` appendix currently has `tab:training_curvature` with columns
κ_out, κ_cent, Rollout AUC, Final MSE, Noise Δ. The plan is to add a Plan SR
column for both open-loop GD and MPC, giving a direct link between the geometry
metrics and downstream task performance.

**Step 1.** Add two columns to `tab:training_curvature`:

```latex
Variant & $\kappa_\text{out}$ & $\kappa_\text{cent}$ & Rollout AUC
        & Final MSE & Noise $\Delta$ & GD SR (\%) & MPC SR (\%) \\
```

Fill from the log files above. Per-column best in bold as before.

**Step 2.** Update the `\textsc{centcos} consistently improves terminal planning
accuracy` paragraph to close the loop:

> \textsc{centcos} achieves the best terminal final-step MSE on both tasks
> ($-14\%$ Point Maze, $-71\%$ Push-T) and also improves open-loop GD planning
> SR by $X$ pp over baseline ($Y\%$ vs $Z\%$), confirming that the rollout MSE
> gain translates to task-level performance.

Fill $X$, $Y$, $Z$ from `logs/plan_gd_*.log` once the runs complete.

**Step 3.** The forward reference in `sec:failure_prediction` (line ~275) says
centcos "may be a prerequisite for centroids to serve as fine-grained planning
objectives." If SR improves, harden this to an affirmative claim:

> \Cref{sec:training} shows that \textsc{centcos} regularization during
> training improves terminal goal accuracy and planning SR (GD: $+X$ pp on
> Point Maze), confirming that shaping centroid geometry during training converts
> post-hoc-coarse centroids into effective planning targets.

If SR does not improve despite MSE gains, keep the hedged language and note the
dissociation between rollout MSE and SR as an open question.
