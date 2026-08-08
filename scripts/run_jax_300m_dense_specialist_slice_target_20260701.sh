#!/usr/bin/env bash
set -euo pipefail

REPO="/home/cyrus/projects/protein-lm"
PY="${PROTEIN_LM_JAX_PYTHON:-${REPO}/.venv/jax-bench/bin/python}"
TRAIN_MANIFEST="${SPECIALIST_TRAIN_MANIFEST:-/home/cyrus/data/protein/distill/esmc6b/train-b12x250000-bert15-20260620/manifest.jsonl}"
VAL_MANIFEST="${SPECIALIST_VAL_MANIFEST:-/home/cyrus/data/protein/distill/esmc6b/val-b12x4096-bert15-seed123-20260620/manifest.jsonl}"
TRAIN_SIDECAR="${SPECIALIST_TRAIN_CLUSTER_SIDECAR_DIR:-/home/cyrus/data/protein/distill/esmc6b/train-b12x250000-bert15-20260620-cluster-sidecar}"
VAL_SIDECAR="${SPECIALIST_VAL_CLUSTER_SIDECAR_DIR:-/home/cyrus/data/protein/distill/esmc6b/val-b12x4096-bert15-seed123-20260620-cluster-sidecar}"
CLUSTER_MAP_NPZ="${SPECIALIST_CLUSTER_MAP_NPZ:-/home/cyrus/data/protein/distill/esmc6b/cluster-maps/kmer-minimizer-e2-m4096-k5-trainval-20260701.npz}"
INIT_NPZ="${SPECIALIST_INIT_NPZ:-/home/cyrus/data/protein/checkpoints/esmc-300m-2024-12-jax.npz}"
EXPERT_ID="${SPECIALIST_EXPERT_ID:-0}"
STAMP="${SPECIALIST_STAMP:-$(date +%Y%m%d-%H%M%S)}"
RUNS_DIR="${SPECIALIST_RUNS_DIR:-${REPO}/runs}"
LOG_DIR="${SPECIALIST_LOG_DIR:-${REPO}/logs}"

STEPS="${SPECIALIST_TARGET_STEPS:-20000}"
VAL_EVERY="${SPECIALIST_TARGET_VAL_EVERY:-250}"
VAL_BATCHES="${SPECIALIST_TARGET_VAL_BATCHES:-64}"
CKPT_EVERY="${SPECIALIST_CKPT_EVERY:-$VAL_EVERY}"
TIME_LIMIT_S="${SPECIALIST_TARGET_TIME_LIMIT_S:-14400}"
LR="${SPECIALIST_LR:-1e-5}"
L2_SP_WEIGHT="${SPECIALIST_L2_SP_WEIGHT:-0}"
SAVE_BEST_CKPT="${SPECIALIST_SAVE_BEST_CKPT:-1}"
EARLY_STOP_PATIENCE="${SPECIALIST_EARLY_STOP_PATIENCE_VALS:-8}"
EARLY_STOP_MIN_DELTA="${SPECIALIST_EARLY_STOP_MIN_DELTA:-0.0002}"
EARLY_STOP_WARMUP_STEPS="${SPECIALIST_EARLY_STOP_WARMUP_STEPS:-1000}"
REQUIRE_POWER_LIMIT_W="${SPECIALIST_REQUIRE_POWER_LIMIT_W:-300}"

cd "$REPO"
mkdir -p "$RUNS_DIR" "$LOG_DIR"

if [[ ! -x "$PY" ]]; then
  echo "[error] missing JAX python: $PY" >&2
  exit 1
fi
for path in "$TRAIN_MANIFEST" "$VAL_MANIFEST" "$TRAIN_SIDECAR/meta.json" \
            "$VAL_SIDECAR/meta.json" "$CLUSTER_MAP_NPZ" "$INIT_NPZ"; do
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

RUN_ID="${SPECIALIST_TARGET_RUN_ID:-dense-300m-specialist-slice-e${EXPERT_ID}-lr${LR}-esmc6b-${STAMP}}"
LOG="$LOG_DIR/${RUN_ID}.log"
JSON="$LOG_DIR/${RUN_ID}.summary.json"

CMD=(
  "$PY" tools/bench_jax_esmc.py
  --size esmc-300m
  --distill_manifest "$TRAIN_MANIFEST"
  --distill_val_manifest "$VAL_MANIFEST"
  --distill_cluster_sidecar_dir "$TRAIN_SIDECAR"
  --distill_val_cluster_sidecar_dir "$VAL_SIDECAR"
  --distill_filter_cluster_map_npz "$CLUSTER_MAP_NPZ"
  --distill_filter_expert_id "$EXPERT_ID"
  --val_every "$VAL_EVERY"
  --val_batches "$VAL_BATCHES"
  --early_stop_patience_vals "$EARLY_STOP_PATIENCE"
  --early_stop_min_delta "$EARLY_STOP_MIN_DELTA"
  --early_stop_warmup_steps "$EARLY_STOP_WARMUP_STEPS"
  --early_stop_metric val_loss
  --distill_combine_batches 1
  --val_distill_combine_batches 1
  --distill_split_batch_size 12
  --distill_temperature 2.0
  --distill_weight 1.0
  --hard_ce_weight 0.5
  --init_checkpoint "$INIT_NPZ"
  --init_checkpoint_source esmc-300m-2024-12-upstream
  --init_checkpoint_format dense
  --init_scheme torch_default
  --batch_size 12
  --seq_len 512
  --dtype bf16
  --attention cudnn
  --remat
  --optimizer adamw
  --lr "$LR"
  --weight_decay 0.1
  --no_weight_decay_embeddings
  --l2_sp_weight "$L2_SP_WEIGHT"
  --grad_clip 1.0
  --lr_schedule wsd
  --lr_decay_frac 0.1
  --lr_min_frac 0.1
  --lr_warmup_steps 1000
  --lr_total_steps 100000000
  --lr_warmup_tokens 2500000
  --lr_total_tokens 1249083846
  --steps "$STEPS"
  --warmup_steps 1
  --time_limit_s "$TIME_LIMIT_S"
  --log_every 50
  --runs_dir "$RUNS_DIR"
  --profile_steps 0
  --ckpt_every "$CKPT_EVERY"
  --run_id "$RUN_ID"
  --json_out "$JSON"
)

if [[ "$SAVE_BEST_CKPT" != "0" ]]; then
  CMD+=(--save_best_ckpt --best_ckpt_metric val_loss)
fi

echo "[launch] ${CMD[*]}" | tee "$LOG"
setsid "${CMD[@]}" >> "$LOG" 2>&1 < /dev/null &
PID=$!
echo "[launch] pid=$PID run_id=$RUN_ID log=$LOG json=$JSON"
echo "[launch] dashboard run dir: $RUNS_DIR/$RUN_ID"
