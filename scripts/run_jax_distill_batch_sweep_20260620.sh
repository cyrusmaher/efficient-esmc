#!/usr/bin/env bash
set -uo pipefail

cd /home/cyrus/projects/protein-lm
mkdir -p logs

MANIFEST=/home/cyrus/data/protein/distill/esmc6b/pilot-b12x20000-bert15-20260619-211157/manifest.jsonl
STAMP=20260620-091315
TIME_LIMIT_S=180
PROFILE_STEPS=512
JAX_PYTHON="${PROTEIN_LM_JAX_PYTHON:-${JAX_PYTHON:-/home/cyrus/projects/protein-lm/.venv/jax-bench/bin/python}}"
if [[ ! -x "${JAX_PYTHON}" ]]; then
  JAX_PYTHON=/tmp/jax-bench-env/bin/python
fi

echo "[sweep] start $(date -Is)"
echo "[sweep] manifest=${MANIFEST}"
echo "[sweep] time_limit_s=${TIME_LIMIT_S} profile_steps=${PROFILE_STEPS}"

for COMBINE in 2 4 8; do
  EFFECTIVE=$((12 * COMBINE))
  RUN_ID="sweep-jax-bf16-150m-distill-combine${COMBINE}-bs${EFFECTIVE}-${STAMP}"
  echo "[sweep] launching combine=${COMBINE} effective_batch=${EFFECTIVE} run_id=${RUN_ID} $(date -Is)"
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
    --time_limit_s "${TIME_LIMIT_S}" \
    --log_every 50 \
    --mask_strategy bert \
    --seed 0 \
    --run_id "${RUN_ID}" \
    --profile_steps "${PROFILE_STEPS}" \
    --profile_json "logs/${RUN_ID}.profile.json" \
    --json_out "logs/${RUN_ID}.summary.json" \
    2>&1 | tee "logs/${RUN_ID}.log"
  STATUS=${PIPESTATUS[0]}
  echo "[sweep] done combine=${COMBINE} status=${STATUS} $(date -Is)"
  if [ "${STATUS}" -ne 0 ]; then
    echo "[sweep] combine=${COMBINE} failed; continuing to next size"
  fi
done

echo "[sweep] complete $(date -Is)"
