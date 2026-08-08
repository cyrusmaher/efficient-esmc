#!/usr/bin/env bash
set -euo pipefail

REPO="/home/cyrus/projects/protein-lm"
PYTHON="${PROTEIN_LM_PYTORCH_PYTHON:-/home/cyrus/miniconda3/envs/protein-esm/bin/python}"
STAMP="${MOE_STAMP:-$(date +%Y%m%d-%H%M%S)}"
EXPERT_COUNTS="${MOE_EXPERT_COUNTS:-1,2,4,6,8,10,12}"
STEPS="${MOE_STEPS:-256}"
WARMUP="${MOE_WARMUP:-8}"
BATCH_SIZE="${MOE_BATCH_SIZE:-2}"
SEQ_LEN="${MOE_SEQ_LEN:-512}"
MASK_RATE="${MOE_MASK_RATE:-0.15}"
PERTURB_MODE="${MOE_PERTURB_MODE:-none}"
PERTURB_FACTOR="${MOE_PERTURB_FACTOR:-0.0}"
SEED="${MOE_SEED:-0}"
OUTPUT_DIR="${MOE_OUTPUT_DIR:-${REPO}/quant_artifacts/moe}"
DEVICE="${MOE_DEVICE:-cuda}"
USE_FLASH_ATTN="${MOE_USE_FLASH_ATTN:-1}"
POWER_LIMIT_W="${MOE_POWER_LIMIT_W:-}"

mkdir -p "$OUTPUT_DIR"
RUN_TAG="esmc6b-moe-capacity-${STAMP}"
JSON="$OUTPUT_DIR/${RUN_TAG}.summary.json"
LOG="$OUTPUT_DIR/${RUN_TAG}.log"

if [[ "$USE_FLASH_ATTN" == "0" ]]; then
  FLASH_ARGS=(--no-use-flash-attn)
else
  FLASH_ARGS=(--use-flash-attn)
fi

if [[ -n "$POWER_LIMIT_W" ]]; then
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[warn] nvidia-smi unavailable; skipping power-limit check" >&2
  else
    CUR_LIMIT=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits 2>/dev/null | awk 'NR==1{print $1}')
    if [[ -n "$CUR_LIMIT" ]]; then
      if awk -v cur="$CUR_LIMIT" -v lim="$POWER_LIMIT_W" 'BEGIN {if (cur > lim) exit 0; exit 1}'; then
        echo "[warn] power.limit=${CUR_LIMIT}W > MOE_POWER_LIMIT_W=${POWER_LIMIT_W}W" >&2
      fi
    fi
  fi
fi

CMD=(
  "$PYTHON" "$REPO/tools/bench_esmc6b_moe_expert_capacity.py"
  --expert_counts "$EXPERT_COUNTS"
  --steps "$STEPS"
  --warmup "$WARMUP"
  --batch-size "$BATCH_SIZE"
  --seq-len "$SEQ_LEN"
  --mask-rate "$MASK_RATE"
  --perturb-factor "$PERTURB_FACTOR"
  --perturb-mode "$PERTURB_MODE"
  --seed "$SEED"
  --teacher-precision bf16
  --device "$DEVICE"
  --json-out "$JSON"
  --stop-on-fail
  "${FLASH_ARGS[@]}"
)

echo "[launch] ${CMD[*]}" | tee -a "$LOG"
nohup "${CMD[@]}" >> "$LOG" 2>&1 &
PID=$!
echo "[launch] pid=$PID log=$LOG json=$JSON" | tee -a "$LOG"
echo "[launch] tail with: tail -f $LOG"
echo "[launch] json updates at: $JSON"
