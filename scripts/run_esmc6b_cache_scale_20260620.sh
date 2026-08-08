#!/usr/bin/env bash
set -euo pipefail

cd /home/cyrus/projects/protein-lm
mkdir -p logs

STAMP=${STAMP:-$(date +%Y%m%d-%H%M%S)}
DATA=${DATA:-/home/cyrus/data/protein/packed/uniref90_clustered}
VAL_BATCH_SIZE=${VAL_BATCH_SIZE:-12}
VAL_BATCHES=${VAL_BATCHES:-4096}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-12}
BASE_STUDENT_BATCH_SIZE=${BASE_STUDENT_BATCH_SIZE:-12}
BASE_TRAIN_BATCHES=${BASE_TRAIN_BATCHES:-250000}
TRAIN_BATCHES=${TRAIN_BATCHES:-$(python3 - "${BASE_STUDENT_BATCH_SIZE}" "${BASE_TRAIN_BATCHES}" "${TRAIN_BATCH_SIZE}" <<'PY'
import math
import sys
base_bs = int(sys.argv[1])
base_batches = int(sys.argv[2])
train_bs = int(sys.argv[3])
print(max(1, math.ceil(base_bs * base_batches / train_bs)))
PY
)}
TRAIN_OUT=${TRAIN_OUT:-/home/cyrus/data/protein/distill/esmc6b/train-b${TRAIN_BATCH_SIZE}x${TRAIN_BATCHES}-bert15-20260620}
VAL_OUT=${VAL_OUT:-/home/cyrus/data/protein/distill/esmc6b/val-b${VAL_BATCH_SIZE}x${VAL_BATCHES}-bert15-seed123-20260620}

PY=/home/cyrus/miniconda3/envs/protein-esm/bin/python

echo "[cache] validation start $(date -Is) out=${VAL_OUT} batch_size=${VAL_BATCH_SIZE} batches=${VAL_BATCHES}"
MPLCONFIGDIR=/tmp/matplotlib "${PY}" tools/cache_esmc6b_teacher_logits.py \
  --out_dir "${VAL_OUT}" \
  --data "${DATA}" \
  --loader clustered \
  --batch_size "${VAL_BATCH_SIZE}" \
  --max_len 512 \
  --mask_strategy bert \
  --mask_rate 0.15 \
  --members_per_cluster 8 \
  --num_workers 0 \
  --seed 123 \
  --batches "${VAL_BATCHES}" \
  --batches_per_shard 128 \
  --resume \
  2>&1 | tee "logs/esmc6b-cache-val-${STAMP}.log"

echo "[cache] train start $(date -Is) out=${TRAIN_OUT} batch_size=${TRAIN_BATCH_SIZE} batches=${TRAIN_BATCHES}"
MPLCONFIGDIR=/tmp/matplotlib "${PY}" tools/cache_esmc6b_teacher_logits.py \
  --out_dir "${TRAIN_OUT}" \
  --data "${DATA}" \
  --loader clustered \
  --batch_size "${TRAIN_BATCH_SIZE}" \
  --max_len 512 \
  --mask_strategy bert \
  --mask_rate 0.15 \
  --members_per_cluster 8 \
  --num_workers 0 \
  --seed 0 \
  --batches "${TRAIN_BATCHES}" \
  --batches_per_shard 128 \
  --resume \
  2>&1 | tee "logs/esmc6b-cache-train250k-${STAMP}.log"

echo "[cache] done $(date -Is)"
echo "[cache] train manifest=${TRAIN_OUT}/manifest.jsonl"
echo "[cache] val manifest=${VAL_OUT}/manifest.jsonl"
