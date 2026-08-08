#!/usr/bin/env bash
set -euo pipefail

REPO="/home/cyrus/projects/protein-lm"
PY="${PROTEIN_LM_JAX_PYTHON:-${REPO}/.venv/jax-bench/bin/python}"
TRAIN_MANIFEST="${MOE_TRAIN_MANIFEST:-/home/cyrus/data/protein/distill/esmc6b/train-b12x250000-bert15-20260620/manifest.jsonl}"
VAL_MANIFEST="${MOE_VAL_MANIFEST:-/home/cyrus/data/protein/distill/esmc6b/val-b12x4096-bert15-seed123-20260620/manifest.jsonl}"
INIT_NPZ="${MOE_INIT_NPZ:-/home/cyrus/data/protein/checkpoints/esmc-300m-2024-12-jax.npz}"
STAMP="${MOE_STAMP:-$(date +%Y%m%d-%H%M%S)}"
RUNS_DIR="${MOE_RUNS_DIR:-${REPO}/runs_smoke}"
LOG_DIR="${MOE_LOG_DIR:-${REPO}/logs}"

STEPS="${MOE_SMOKE_STEPS:-4}"
VAL_EVERY="${MOE_SMOKE_VAL_EVERY:-2}"
VAL_BATCHES="${MOE_SMOKE_VAL_BATCHES:-4}"
COMBINE="${MOE_COMBINE:-1}"
LR="${MOE_LR:-1e-5}"
CAPACITY="${MOE_CAPACITY_FACTOR:-1.25}"
ROUTER_NOISE="${MOE_ROUTER_NOISE:-0.1}"
PERTURB="${MOE_PERTURB_FACTOR:-0.01}"
REQUIRE_POWER_LIMIT_W="${MOE_REQUIRE_POWER_LIMIT_W:-300}"

cd "$REPO"
mkdir -p "$RUNS_DIR" "$LOG_DIR"

if [[ ! -x "$PY" ]]; then
  echo "[error] missing JAX python: $PY" >&2
  exit 1
fi
for path in "$TRAIN_MANIFEST" "$VAL_MANIFEST" "$INIT_NPZ"; do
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

COMMON=(
  "$PY" tools/bench_jax_esmc.py
  --size esmc-300m
  --distill_manifest "$TRAIN_MANIFEST"
  --distill_val_manifest "$VAL_MANIFEST"
  --val_every "$VAL_EVERY"
  --val_batches "$VAL_BATCHES"
  --distill_combine_batches "$COMBINE"
  --distill_split_batch_size 12
  --distill_temperature 2.0
  --distill_weight 1.0
  --hard_ce_weight 0.5
  --init_checkpoint "$INIT_NPZ"
  --init_checkpoint_source esmc-300m-2024-12-upstream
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
  --log_every 1
  --runs_dir "$RUNS_DIR"
  --profile_steps 0
)

DENSE_RUN="smoke-300m-dense-esmc6b-${STAMP}"
MOE_RUN="smoke-300m-moe-e2-last8-esmc6b-${STAMP}"

echo "[smoke] dense run_id=$DENSE_RUN"
"${COMMON[@]}" \
  --run_id "$DENSE_RUN" \
  --json_out "$LOG_DIR/${DENSE_RUN}.summary.json" \
  2>&1 | tee "$LOG_DIR/${DENSE_RUN}.log"

echo "[smoke] moe run_id=$MOE_RUN"
"${COMMON[@]}" \
  --run_id "$MOE_RUN" \
  --moe_num_experts 2 \
  --moe_top_k 1 \
  --moe_layers last8 \
  --moe_capacity_factor "$CAPACITY" \
  --moe_perturb_factor "$PERTURB" \
  --moe_load_balance_weight 0.01 \
  --moe_router_noise "$ROUTER_NOISE" \
  --json_out "$LOG_DIR/${MOE_RUN}.summary.json" \
  2>&1 | tee "$LOG_DIR/${MOE_RUN}.log"

echo "[smoke] done dense=$RUNS_DIR/$DENSE_RUN moe=$RUNS_DIR/$MOE_RUN"
