#!/usr/bin/env bash
set -euo pipefail

cd /home/cyrus/projects/protein-lm
mkdir -p logs runs_lrfinder

TRAIN_MANIFEST=${TRAIN_MANIFEST:-/home/cyrus/data/protein/distill/esmc6b/train-b12x250000-bert15-20260620/manifest.jsonl}
VAL_MANIFEST=${VAL_MANIFEST:-/home/cyrus/data/protein/distill/esmc6b/val-b12x4096-bert15-seed123-20260620/manifest.jsonl}
INIT_NPZ=${INIT_NPZ:-/home/cyrus/data/protein/checkpoints/esmc-300m-2024-12-jax.npz}
JAX_PYTHON=${PROTEIN_LM_JAX_PYTHON:-${JAX_PYTHON:-/home/cyrus/projects/protein-lm/.venv/jax-bench/bin/python}}
if [[ ! -x "${JAX_PYTHON}" ]]; then
  JAX_PYTHON=/tmp/jax-bench-env/bin/python
fi
STAMP=${STAMP:-$(date +%Y%m%d-%H%M%S)}
LRS=${LRS:-"0.000001 0.000003 0.00001 0.00003 0.00006"}
STEPS=${STEPS:-1500}
VAL_EVERY=${VAL_EVERY:-500}
VAL_BATCHES=${VAL_BATCHES:-64}
COMBINE=${COMBINE:-1}
DISTILL_SPLIT_BATCH_SIZE=${DISTILL_SPLIT_BATCH_SIZE:-12}
LR_WARMUP_TOKENS=${LR_WARMUP_TOKENS:-2500000}
LR_TOTAL_TOKENS=${LR_TOTAL_TOKENS:-1249083846}
TIME_LIMIT_S=${TIME_LIMIT_S:-1200}

if [[ ! -x "${JAX_PYTHON}" ]]; then
  echo "[sweep] missing executable JAX_PYTHON=${JAX_PYTHON}" >&2
  exit 1
fi

for lr in ${LRS}; do
  tag=${lr//./p}
  RUN_ID="lrf-300m-esmc6b-from-esmc300m-lr${tag}-${STAMP}"
  echo "[sweep] start $(date -Is) run_id=${RUN_ID} lr=${lr}"
  "${JAX_PYTHON}" tools/bench_jax_esmc.py \
    --size esmc-300m \
    --distill_manifest "${TRAIN_MANIFEST}" \
    --distill_val_manifest "${VAL_MANIFEST}" \
    --val_every "${VAL_EVERY}" \
    --val_batches "${VAL_BATCHES}" \
    --distill_combine_batches "${COMBINE}" \
    --distill_split_batch_size "${DISTILL_SPLIT_BATCH_SIZE}" \
    --distill_temperature 2.0 \
    --distill_weight 1.0 \
    --hard_ce_weight 0.5 \
    --init_checkpoint "${INIT_NPZ}" \
    --init_checkpoint_source esmc-300m-2024-12 \
    --batch_size 12 \
    --seq_len 512 \
    --dtype bf16 \
    --attention cudnn \
    --remat \
    --optimizer adamw \
    --lr "${lr}" \
    --weight_decay 0.1 \
    --no_weight_decay_embeddings \
    --grad_clip 1.0 \
    --lr_schedule wsd \
    --lr_decay_frac 0.1 \
    --lr_min_frac 0.1 \
    --lr_warmup_steps 1000 \
    --lr_total_steps 100000000 \
    --lr_warmup_tokens "${LR_WARMUP_TOKENS}" \
    --lr_total_tokens "${LR_TOTAL_TOKENS}" \
    --steps "${STEPS}" \
    --warmup_steps 1 \
    --time_limit_s "${TIME_LIMIT_S}" \
    --log_every 50 \
    --mask_strategy bert \
    --seed 0 \
    --run_id "${RUN_ID}" \
    --runs_dir /home/cyrus/projects/protein-lm/runs_lrfinder \
    --profile_steps 0 \
    --ckpt_every 0 \
    --json_out "logs/${RUN_ID}.summary.json" \
    2>&1 | tee "logs/${RUN_ID}.log"
  echo "[sweep] done $(date -Is) run_id=${RUN_ID}"
done
