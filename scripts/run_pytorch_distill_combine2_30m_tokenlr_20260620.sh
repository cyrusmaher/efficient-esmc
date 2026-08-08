#!/usr/bin/env bash
set -euo pipefail

cd /home/cyrus/projects/protein-lm
mkdir -p logs

MANIFEST=/home/cyrus/data/protein/distill/esmc6b/pilot-b12x20000-bert15-20260619-211157/manifest.jsonl
EXPECTED_SHA=55833b32c282ded79d82a2786db368be90b022010735bb940ff45142a4af9e81

# Match the original batch-12 step schedule per real token:
#   cache_tokens/cache_batches ~= 4994.82065
#   warmup 2000 steps -> 9,989,641 tokens
#   total 80000 steps -> 399,585,652 tokens
LR_WARMUP_TOKENS=9989641
LR_TOTAL_TOKENS=399585652

STAMP=${STAMP:-$(date +%Y%m%d-%H%M%S)}
RUN_ID="distill-esmc-lib-bf16-150m-combine2-30m-tokenlr-${STAMP}"

echo "[run] start $(date -Is)"
echo "[run] run_id=${RUN_ID}"
echo "[run] manifest=${MANIFEST}"
echo "[run] lr_warmup_tokens=${LR_WARMUP_TOKENS}"
echo "[run] lr_total_tokens=${LR_TOTAL_TOKENS}"

/home/cyrus/miniconda3/envs/protein-esm/bin/python src/train.py \
  --arm esmc \
  --size esmc-150m \
  --distill_manifest "${MANIFEST}" \
  --distill_combine_batches 2 \
  --distill_temperature 2.0 \
  --distill_weight 1.0 \
  --hard_ce_weight 0.5 \
  --batch_size 12 \
  --max_len 512 \
  --precision bf16 \
  --optimizer adamw \
  --lr 0.0003 \
  --warmup 1000 \
  --lr_total_steps 40000 \
  --lr_warmup_tokens "${LR_WARMUP_TOKENS}" \
  --lr_total_tokens "${LR_TOTAL_TOKENS}" \
  --steps 100000000 \
  --time_limit_s 1800 \
  --log_every 50 \
  --mask_strategy bert \
  --seed 0 \
  --num_workers 0 \
  --ckpt_every 0 \
  --run_id "${RUN_ID}" \
  --expected_first_batch_sha256 "${EXPECTED_SHA}" \
  --profile_steps 1024 \
  --profile_json "logs/${RUN_ID}.profile.json" \
  2>&1 | tee "logs/${RUN_ID}.log"

echo "[run] complete $(date -Is)"
