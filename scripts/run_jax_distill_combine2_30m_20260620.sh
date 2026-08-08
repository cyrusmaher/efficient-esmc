#!/usr/bin/env bash
set -euo pipefail

cd /home/cyrus/projects/protein-lm
mkdir -p logs

MANIFEST=/home/cyrus/data/protein/distill/esmc6b/pilot-b12x20000-bert15-20260619-211157/manifest.jsonl
STAMP=20260620-092812
RUN_ID="distill-jax-bf16-150m-combine2-30m-${STAMP}"
JAX_PYTHON="${PROTEIN_LM_JAX_PYTHON:-${JAX_PYTHON:-/home/cyrus/projects/protein-lm/.venv/jax-bench/bin/python}}"
if [[ ! -x "${JAX_PYTHON}" ]]; then
  JAX_PYTHON=/tmp/jax-bench-env/bin/python
fi

echo "[run] start $(date -Is)"
echo "[run] run_id=${RUN_ID}"
echo "[run] manifest=${MANIFEST}"

"${JAX_PYTHON}" tools/bench_jax_esmc.py \
  --distill_manifest "${MANIFEST}" \
  --distill_combine_batches 2 \
  --distill_temperature 2.0 \
  --distill_weight 1.0 \
  --hard_ce_weight 0.5 \
  --batch_size 12 \
  --seq_len 512 \
  --dtype bf16 \
  --attention cudnn \
  --optimizer adamw \
  --lr 0.0003 \
  --lr_warmup_steps 2000 \
  --lr_total_steps 80000 \
  --steps 100000000 \
  --warmup_steps 10 \
  --time_limit_s 1800 \
  --log_every 50 \
  --mask_strategy bert \
  --seed 0 \
  --run_id "${RUN_ID}" \
  --profile_steps 1024 \
  --profile_json "logs/${RUN_ID}.profile.json" \
  --json_out "logs/${RUN_ID}.summary.json" \
  2>&1 | tee "logs/${RUN_ID}.log"

echo "[run] complete $(date -Is)"
