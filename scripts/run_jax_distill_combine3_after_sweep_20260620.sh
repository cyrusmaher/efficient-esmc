#!/usr/bin/env bash
set -euo pipefail

cd /home/cyrus/projects/protein-lm
mkdir -p logs

MANIFEST=/home/cyrus/data/protein/distill/esmc6b/pilot-b12x20000-bert15-20260619-211157/manifest.jsonl
STAMP=20260620-092033
COMBINE=3
EFFECTIVE=$((12 * COMBINE))
RUN_ID="sweep-jax-bf16-150m-distill-combine${COMBINE}-bs${EFFECTIVE}-${STAMP}"
JAX_PYTHON="${PROTEIN_LM_JAX_PYTHON:-${JAX_PYTHON:-/home/cyrus/projects/protein-lm/.venv/jax-bench/bin/python}}"
if [[ ! -x "${JAX_PYTHON}" ]]; then
  JAX_PYTHON=/tmp/jax-bench-env/bin/python
fi

echo "[combine3] start $(date -Is)"
while pgrep -f "tools/bench_jax_esmc.py --distill_manifest" >/dev/null; do
  echo "[combine3] waiting for active JAX bench to finish $(date -Is)"
  sleep 15
done

echo "[combine3] launching run_id=${RUN_ID} effective_batch=${EFFECTIVE} $(date -Is)"
"${JAX_PYTHON}" tools/bench_jax_esmc.py \
  --distill_manifest "${MANIFEST}" \
  --distill_combine_batches "${COMBINE}" \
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
  --time_limit_s 180 \
  --log_every 50 \
  --mask_strategy bert \
  --seed 0 \
  --run_id "${RUN_ID}" \
  --profile_steps 512 \
  --profile_json "logs/${RUN_ID}.profile.json" \
  --json_out "logs/${RUN_ID}.summary.json" \
  2>&1 | tee "logs/${RUN_ID}.log"

echo "[combine3] complete $(date -Is)"
