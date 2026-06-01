#!/bin/bash
# run_sae_multiseed.sh — launch all SAE (fd6/fd7) multi-seed eval runs in parallel
# Usage: bash run_sae_multiseed.sh

set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
WM="${STABLEWM_HOME:-${HOME}/.stable-wm}"
PY="${PYTHON:-python3}"
export STABLEWM_HOME=$WM
export MUJOCO_GL=osmesa

echo "Launching 18 SAE eval runs across GPUs 0-7..."

# ---- Push-T in-distribution (seeds 40-44, offset=25, budget=50) ----
for IDX in 0 1 2 3 4; do
  SEED=$((40 + IDX))
  GPU=$IDX
  LOG=/tmp/sae_pusht_indist_s${SEED}.log
  CUDA_VISIBLE_DEVICES=$GPU $PY eval_feature_dict.py \
    --config-name=pusht policy=pusht/lewm solver=cem \
    seed=$SEED eval.goal_offset_steps=25 eval.eval_budget=50 \
    +use_sae_dict=true \
    "output.filename=pusht/gap_exp/indist_sae_s${SEED}.txt" \
    > $LOG 2>&1 &
  echo "  pusht indist s$SEED → GPU $GPU  PID $!"
done

# ---- Push-T OOD (seeds 40,41,43,44, offset=75, budget=100) ----
GPU_OOD=(5 6 7 0)
IDX=0
for SEED in 40 41 43 44; do
  GPU=${GPU_OOD[$IDX]}
  LOG=/tmp/sae_pusht_ood_s${SEED}.log
  CUDA_VISIBLE_DEVICES=$GPU $PY eval_feature_dict.py \
    --config-name=pusht policy=pusht/lewm solver=cem \
    seed=$SEED eval.goal_offset_steps=75 eval.eval_budget=100 \
    +use_sae_dict=true \
    "output.filename=pusht/gap_exp/ood_sae_s${SEED}.txt" \
    > $LOG 2>&1 &
  echo "  pusht ood   s$SEED → GPU $GPU  PID $!"
  IDX=$((IDX + 1))
done

# ---- TwoRoom in-distribution (seeds 40-44, offset=25, budget=50) ----
GPU_TR_INDIST=(1 2 3 4 5)
IDX=0
for SEED in 40 41 42 43 44; do
  GPU=${GPU_TR_INDIST[$IDX]}
  LOG=/tmp/sae_tworoom_indist_s${SEED}.log
  CUDA_VISIBLE_DEVICES=$GPU $PY eval_feature_dict.py \
    --config-name=tworoom policy=tworoom/lewm solver=cem \
    seed=$SEED eval.goal_offset_steps=25 eval.eval_budget=50 \
    +use_sae_dict=true \
    "output.filename=tworoom/gap_exp/indist_sae_s${SEED}.txt" \
    > $LOG 2>&1 &
  echo "  tworoom indist s$SEED → GPU $GPU  PID $!"
  IDX=$((IDX + 1))
done

# ---- TwoRoom OOD (seeds 40,41,43,44, offset=75, budget=100) ----
GPU_TR_OOD=(6 7 0 1)
IDX=0
for SEED in 40 41 43 44; do
  GPU=${GPU_TR_OOD[$IDX]}
  LOG=/tmp/sae_tworoom_ood_s${SEED}.log
  CUDA_VISIBLE_DEVICES=$GPU $PY eval_feature_dict.py \
    --config-name=tworoom policy=tworoom/lewm solver=cem \
    seed=$SEED eval.goal_offset_steps=75 eval.eval_budget=100 \
    +use_sae_dict=true \
    "output.filename=tworoom/gap_exp/ood_sae_s${SEED}.txt" \
    > $LOG 2>&1 &
  echo "  tworoom ood   s$SEED → GPU $GPU  PID $!"
  IDX=$((IDX + 1))
done

echo ""
echo "All 18 jobs submitted. Monitor with: nvidia-smi"
echo "Logs: /tmp/sae_{pusht,tworoom}_{indist,ood}_s{seed}.log"
wait
echo "All done."
