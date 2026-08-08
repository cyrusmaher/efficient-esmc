#!/usr/bin/env bash
set -euo pipefail

REPO="/home/cyrus/projects/protein-lm"
PY="${PROTEIN_LM_JAX_PYTHON:-${REPO}/.venv/jax-bench/bin/python}"
PY_HOME="${PROTEIN_LM_JAX_PYTHONHOME:-${REPO}/.venv/jax-bench}"
TRAIN_DATA="${DLM_TRAIN_DATA:-/home/cyrus/data/protein/packed/uniref90_clustered}"
VAL_DATA="${DLM_VAL_DATA:-/home/cyrus/data/protein/packed/uniref50_val}"
INIT_NPZ="${DLM_INIT_NPZ:-/home/cyrus/data/protein/checkpoints/esmc-300m-2024-12-jax.npz}"
STAMP="${DLM_STAMP:-$(date +%Y%m%d-%H%M%S)}"
RUNS_DIR="${DLM_RUNS_DIR:-${REPO}/runs_smoke}"
LOG_DIR="${DLM_LOG_DIR:-${REPO}/logs}"

STEPS="${DLM_SMOKE_STEPS:-500}"
VAL_EVERY="${DLM_VAL_EVERY:-100}"
VAL_BATCHES="${DLM_VAL_BATCHES:-64}"
CKPT_EVERY="${DLM_CKPT_EVERY:-0}"
SAVE_BEST_CKPT="${DLM_SAVE_BEST_CKPT:-0}"
EARLY_STOP_PATIENCE_VALS="${DLM_EARLY_STOP_PATIENCE_VALS:-0}"
EARLY_STOP_MIN_DELTA="${DLM_EARLY_STOP_MIN_DELTA:-0}"
EARLY_STOP_WARMUP_STEPS="${DLM_EARLY_STOP_WARMUP_STEPS:-0}"
EARLY_STOP_METRIC="${DLM_EARLY_STOP_METRIC:-val_loss}"
BATCH_SIZE="${DLM_BATCH_SIZE:-12}"
SEQ_LEN="${DLM_SEQ_LEN:-512}"
LOG_EVERY="${DLM_LOG_EVERY:-50}"
LR_WARMUP_STEPS="${DLM_LR_WARMUP_STEPS:-1000}"
LR_TOTAL_STEPS="${DLM_LR_TOTAL_STEPS:-100000000}"
LR="${DLM_LR:-1e-6}"
DIFFUSION_MIN_T="${DLM_DIFFUSION_MIN_T:-0.001}"
DIFFUSION_MAX_T="${DLM_DIFFUSION_MAX_T:-1.0}"
REQUIRE_POWER_LIMIT_W="${DLM_REQUIRE_POWER_LIMIT_W:-300}"
TIME_LIMIT_S="${DLM_TIME_LIMIT_S:-0}"

cd "$REPO"
mkdir -p "$RUNS_DIR" "$LOG_DIR"

if [[ ! -x "$PY" ]]; then
  echo "[error] missing JAX python: $PY" >&2
  exit 1
fi
for path in "$TRAIN_DATA.bin" "$TRAIN_DATA.idx" "$VAL_DATA.bin" "$VAL_DATA.idx" "$INIT_NPZ"; do
  if [[ ! -s "$path" ]]; then
    echo "[error] missing required input: $path" >&2
    exit 1
  fi
done

POWER_LIMIT="$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | awk 'NR==1{print $1}')"
awk -v cur="$POWER_LIMIT" -v max="$REQUIRE_POWER_LIMIT_W" 'BEGIN { exit !(cur <= max + 0.01) }' || {
  echo "[error] GPU power limit ${POWER_LIMIT}W exceeds required ${REQUIRE_POWER_LIMIT_W}W" >&2
  exit 1
}

RUN_ID="${DLM_RUN_ID:-smoke-300m-diffusion-lm-lr${LR}-u${DIFFUSION_MIN_T}-${DIFFUSION_MAX_T}-${STAMP}}"
LOG="$LOG_DIR/${RUN_ID}.log"
JSON="$LOG_DIR/${RUN_ID}.summary.json"

CMD=(
  "$PY" tools/bench_jax_esmc.py
  --size esmc-300m
  --objective diffusion_lm
  --diffusion_min_t "$DIFFUSION_MIN_T"
  --diffusion_max_t "$DIFFUSION_MAX_T"
  --loader packed
  --data "$TRAIN_DATA"
  --val_data "$VAL_DATA"
  --val_every "$VAL_EVERY"
  --val_batches "$VAL_BATCHES"
  --mask_rate 0
  --mask_strategy mask
  --init_checkpoint "$INIT_NPZ"
  --init_checkpoint_source esmc-300m-2024-12-upstream
  --init_checkpoint_format dense
  --init_scheme torch_default
  --batch_size "$BATCH_SIZE"
  --seq_len "$SEQ_LEN"
  --dtype bf16
  --attention cudnn
  --remat
  --optimizer adamw
  --lr "$LR"
  --weight_decay 0.1
  --no_weight_decay_embeddings
  --grad_clip 1.0
  --lr_schedule wsd
  --lr_decay_frac 0.1
  --lr_min_frac 0.1
  --lr_warmup_steps "$LR_WARMUP_STEPS"
  --lr_total_steps "$LR_TOTAL_STEPS"
  --steps "$STEPS"
  --time_limit_s "$TIME_LIMIT_S"
  --warmup_steps 1
  --log_every "$LOG_EVERY"
  --runs_dir "$RUNS_DIR"
  --profile_steps 0
  --ckpt_every "$CKPT_EVERY"
  --run_id "$RUN_ID"
  --json_out "$JSON"
)

if [[ "$SAVE_BEST_CKPT" != "0" ]]; then
  CMD+=(--save_best_ckpt --best_ckpt_metric val_loss)
fi
if [[ "$EARLY_STOP_PATIENCE_VALS" != "0" ]]; then
  CMD+=(
    --early_stop_patience_vals "$EARLY_STOP_PATIENCE_VALS"
    --early_stop_min_delta "$EARLY_STOP_MIN_DELTA"
    --early_stop_warmup_steps "$EARLY_STOP_WARMUP_STEPS"
    --early_stop_metric "$EARLY_STOP_METRIC"
  )
fi

echo "[launch] PYTHONHOME=$PY_HOME ${CMD[*]}" | tee "$LOG"
PYTHONHOME="$PY_HOME" "${CMD[@]}" 2>&1 | tee -a "$LOG"
echo "[smoke] done run=${RUNS_DIR}/${RUN_ID} json=${JSON}"
