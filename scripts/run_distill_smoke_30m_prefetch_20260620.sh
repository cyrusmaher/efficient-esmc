#!/usr/bin/env bash
set -euo pipefail

cd /home/cyrus/projects/protein-lm
mkdir -p logs

MANIFEST=/home/cyrus/data/protein/distill/esmc6b/pilot-b12x20000-bert15-20260619-211157/manifest.jsonl
EXPECTED_SHA=40af42be5979870dfa9cce480030c5f204a31e33fcd13c44f72d3908452bdcd0
STAMP=20260620-085215
JAX_PYTHON="${PROTEIN_LM_JAX_PYTHON:-${JAX_PYTHON:-/home/cyrus/projects/protein-lm/.venv/jax-bench/bin/python}}"
if [[ ! -x "${JAX_PYTHON}" ]]; then
  JAX_PYTHON=/tmp/jax-bench-env/bin/python
fi

JAX_RUN=smoke-jax-bf16-150m-distill-prefetch-30m-${STAMP}
PT_RUN=smoke-esmc-lib-bf16-150m-distill-prefetch-30m-${STAMP}

echo "[queue] start $(date -Is)"
echo "[queue] manifest=${MANIFEST}"
echo "[queue] jax_run=${JAX_RUN}"
echo "[queue] pt_run=${PT_RUN}"

echo "[queue] launching JAX $(date -Is)"
"${JAX_PYTHON}" tools/bench_jax_esmc.py \
  --distill_manifest "${MANIFEST}" \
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
  --run_id "${JAX_RUN}" \
  --expected_first_batch_sha256 "${EXPECTED_SHA}" \
  --profile_steps 1024 \
  --profile_json "logs/${JAX_RUN}.profile.json" \
  --json_out "logs/${JAX_RUN}.summary.json" \
  2>&1 | tee "logs/${JAX_RUN}.log"

echo "[queue] JAX done $(date -Is)"
echo "[queue] launching PyTorch ESMC library $(date -Is)"
/home/cyrus/miniconda3/envs/protein-esm/bin/python src/train.py \
  --arm esmc \
  --size esmc-150m \
  --distill_manifest "${MANIFEST}" \
  --distill_temperature 2.0 \
  --distill_weight 1.0 \
  --hard_ce_weight 0.5 \
  --batch_size 12 \
  --max_len 512 \
  --precision bf16 \
  --optimizer adamw \
  --lr 0.0003 \
  --warmup 2000 \
  --lr_total_steps 80000 \
  --steps 100000000 \
  --time_limit_s 1800 \
  --log_every 50 \
  --mask_strategy bert \
  --seed 0 \
  --num_workers 0 \
  --ckpt_every 0 \
  --run_id "${PT_RUN}" \
  --expected_first_batch_sha256 "${EXPECTED_SHA}" \
  --profile_steps 1024 \
  --profile_json "logs/${PT_RUN}.profile.json" \
  2>&1 | tee "logs/${PT_RUN}.log"

echo "[queue] PyTorch ESMC library done $(date -Is)"
echo "[queue] complete $(date -Is)"
