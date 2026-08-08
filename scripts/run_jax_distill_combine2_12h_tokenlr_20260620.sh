#!/usr/bin/env bash
set -euo pipefail

cd /home/cyrus/projects/protein-lm
mkdir -p logs

MANIFEST=/home/cyrus/data/protein/distill/esmc6b/pilot-b12x20000-bert15-20260619-211157/manifest.jsonl
EXPECTED_SHA=55833b32c282ded79d82a2786db368be90b022010735bb940ff45142a4af9e81

# Match the original batch-12 step schedule per real token.
LR_WARMUP_TOKENS=9989641
LR_TOTAL_TOKENS=399585652

STAMP=${STAMP:-$(date +%Y%m%d-%H%M%S)}
RUN_ID="distill-jax-bf16-150m-combine2-12h-tokenlr-gpt2init-${STAMP}"
JAX_PYTHON="${PROTEIN_LM_JAX_PYTHON:-${JAX_PYTHON:-/home/cyrus/projects/protein-lm/.venv/jax-bench/bin/python}}"
if [[ ! -x "${JAX_PYTHON}" ]]; then
  JAX_PYTHON=/tmp/jax-bench-env/bin/python
fi

echo "[run] start $(date -Is)"
echo "[run] run_id=${RUN_ID}"
echo "[run] manifest=${MANIFEST}"
echo "[run] lr_warmup_tokens=${LR_WARMUP_TOKENS}"
echo "[run] lr_total_tokens=${LR_TOTAL_TOKENS}"

"${JAX_PYTHON}" tools/bench_jax_esmc.py \
  --distill_manifest "${MANIFEST}" \
  --distill_combine_batches 2 \
  --distill_temperature 2.0 \
  --distill_weight 1.0 \
  --hard_ce_weight 0.5 \
  --init_scheme gpt2_residual_scaled \
  --init_std 0.02 \
  --batch_size 12 \
  --seq_len 512 \
  --dtype bf16 \
  --attention cudnn \
  --optimizer adamw \
  --lr 0.0003 \
  --lr_warmup_steps 1000 \
  --lr_total_steps 40000 \
  --lr_warmup_tokens "${LR_WARMUP_TOKENS}" \
  --lr_total_tokens "${LR_TOTAL_TOKENS}" \
  --steps 100000000 \
  --warmup_steps 1 \
  --time_limit_s 43200 \
  --log_every 50 \
  --mask_strategy bert \
  --seed 0 \
  --run_id "${RUN_ID}" \
  --expected_first_batch_sha256 "${EXPECTED_SHA}" \
  --profile_steps 2048 \
  --profile_json "logs/${RUN_ID}.profile.json" \
  --json_out "logs/${RUN_ID}.summary.json" \
  2>&1 | tee "logs/${RUN_ID}.log"

echo "[run] complete $(date -Is)"
