#!/usr/bin/env bash
set -euo pipefail

cd /home/cyrus/projects/protein-lm
mkdir -p logs

TRAIN_MANIFEST=${TRAIN_MANIFEST:-/home/cyrus/data/protein/distill/esmc6b/train-b12x250000-bert15-20260620/manifest.jsonl}
VAL_MANIFEST=${VAL_MANIFEST:-/home/cyrus/data/protein/distill/esmc6b/val-b12x4096-bert15-seed123-20260620/manifest.jsonl}
INIT_NPZ=${INIT_NPZ:-/home/cyrus/data/protein/checkpoints/esmc-300m-2024-12-jax.npz}
STAMP=${STAMP:-$(date +%Y%m%d-%H%M%S)}
COMBINE=${COMBINE:-1}
DISTILL_SPLIT_BATCH_SIZE=${DISTILL_SPLIT_BATCH_SIZE:-12}
LR=${LR:-0.0002}
LR_WARMUP_TOKENS=${LR_WARMUP_TOKENS:-10000000}
LR_TOTAL_TOKENS=${LR_TOTAL_TOKENS:-$(python3 - "${TRAIN_MANIFEST}" <<'PY'
import json
import sys
total = 0
with open(sys.argv[1]) as f:
    for line in f:
        if line.strip():
            total += int(json.loads(line).get("real_tokens", 0))
print(total)
PY
)}
TIME_LIMIT_S=${TIME_LIMIT_S:-43200}
RUN_ID=${RUN_ID:-distill-jax-bf16-300m-from-esmc300m-wsd-c${COMBINE}-${STAMP}}

if [[ ! -f "${INIT_NPZ}" ]]; then
  echo "[run] missing ${INIT_NPZ}; export it first with scripts/export_esmc300m_jax_20260620.sh" >&2
  exit 1
fi
if [[ ! -f "${TRAIN_MANIFEST}" ]]; then
  echo "[run] missing ${TRAIN_MANIFEST}; generate cache first with scripts/run_esmc6b_cache_scale_20260620.sh" >&2
  exit 1
fi
if [[ ! -f "${VAL_MANIFEST}" ]]; then
  echo "[run] missing ${VAL_MANIFEST}; generate cache first with scripts/run_esmc6b_cache_scale_20260620.sh" >&2
  exit 1
fi

echo "[run] start $(date -Is)"
echo "[run] run_id=${RUN_ID}"
echo "[run] train_manifest=${TRAIN_MANIFEST}"
echo "[run] val_manifest=${VAL_MANIFEST}"
echo "[run] init=${INIT_NPZ}"
echo "[run] combine=${COMBINE} split_batch_size=${DISTILL_SPLIT_BATCH_SIZE} lr=${LR} lr_total_tokens=${LR_TOTAL_TOKENS}"
JAX_PYTHON="${PROTEIN_LM_JAX_PYTHON:-${JAX_PYTHON:-/home/cyrus/projects/protein-lm/.venv/jax-bench/bin/python}}"
if [[ ! -x "${JAX_PYTHON}" ]]; then
  JAX_PYTHON=/tmp/jax-bench-env/bin/python
fi

"${JAX_PYTHON}" tools/bench_jax_esmc.py \
  --size esmc-300m \
  --distill_manifest "${TRAIN_MANIFEST}" \
  --distill_val_manifest "${VAL_MANIFEST}" \
  --val_every 500 \
  --val_batches 4 \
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
  --lr "${LR}" \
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
  --steps 100000000 \
  --warmup_steps 1 \
  --time_limit_s "${TIME_LIMIT_S}" \
  --log_every 50 \
  --mask_strategy bert \
  --seed 0 \
  --run_id "${RUN_ID}" \
  --profile_steps 2048 \
  --profile_json "logs/${RUN_ID}.profile.json" \
  --ckpt_every 5000 \
  --json_out "logs/${RUN_ID}.summary.json" \
  2>&1 | tee "logs/${RUN_ID}.log"

echo "[run] complete $(date -Is)"
