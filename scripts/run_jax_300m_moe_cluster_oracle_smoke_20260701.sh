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
SIDECAR_ROOT="${MOE_CLUSTER_SIDECAR_ROOT:-${RUNS_DIR}/cluster_sidecars/${STAMP}}"
TRAIN_SIDECAR="${MOE_TRAIN_CLUSTER_SIDECAR_DIR:-${SIDECAR_ROOT}/train}"
VAL_SIDECAR="${MOE_VAL_CLUSTER_SIDECAR_DIR:-${SIDECAR_ROOT}/val}"
CLUSTER_MAP_NPZ="${MOE_CLUSTER_MAP_NPZ:-}"

STEPS="${MOE_SMOKE_STEPS:-4}"
WARMUP_STEPS="${MOE_SMOKE_WARMUP_STEPS:-1}"
VAL_EVERY="${MOE_SMOKE_VAL_EVERY:-2}"
VAL_BATCHES="${MOE_SMOKE_VAL_BATCHES:-4}"
COMBINE="${MOE_COMBINE:-1}"
VAL_COMBINE="${MOE_VAL_COMBINE:-$COMBINE}"
LR="${MOE_LR:-1e-5}"
EXPERTS="${MOE_NUM_EXPERTS:-2}"
LAYERS="${MOE_LAYERS:-last8}"
CAPACITY="${MOE_CAPACITY_FACTOR:-2.0}"
PERTURB="${MOE_PERTURB_FACTOR:-0.01}"
ROUTER_CE="${MOE_CLUSTER_ROUTER_CE_WEIGHT:-0.1}"
ROUTER_NOISE="${MOE_ROUTER_NOISE:-0.0}"
REQUIRE_POWER_LIMIT_W="${MOE_REQUIRE_POWER_LIMIT_W:-300}"

cd "$REPO"
mkdir -p "$RUNS_DIR" "$LOG_DIR" "$SIDECAR_ROOT"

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
if [[ -n "$CLUSTER_MAP_NPZ" && ! -s "$CLUSTER_MAP_NPZ" ]]; then
  echo "[error] missing cluster map: $CLUSTER_MAP_NPZ" >&2
  exit 1
fi

POWER_LIMIT="$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | awk 'NR==1{print $1}')"
awk -v cur="$POWER_LIMIT" -v max="$REQUIRE_POWER_LIMIT_W" 'BEGIN { exit !(cur <= max + 0.01) }' || {
  echo "[error] GPU power limit ${POWER_LIMIT}W exceeds required ${REQUIRE_POWER_LIMIT_W}W" >&2
  exit 1
}

TRAIN_LIMIT=$(( (STEPS + WARMUP_STEPS + 3) * COMBINE ))
VAL_LIMIT=$(( VAL_BATCHES * VAL_COMBINE ))

echo "[sidecar] train first ${TRAIN_LIMIT} cached batches -> ${TRAIN_SIDECAR}"
"$PY" tools/annotate_distill_clusters.py \
  --manifest "$TRAIN_MANIFEST" \
  --out_dir "$TRAIN_SIDECAR" \
  --limit_batches "$TRAIN_LIMIT" \
  --overwrite

echo "[sidecar] val first ${VAL_LIMIT} cached batches -> ${VAL_SIDECAR}"
"$PY" tools/annotate_distill_clusters.py \
  --manifest "$VAL_MANIFEST" \
  --out_dir "$VAL_SIDECAR" \
  --limit_batches "$VAL_LIMIT" \
  --overwrite

RUN_ID="smoke-300m-moe-cluster-oracle-e${EXPERTS}-${STAMP}"
MAP_ARGS=()
if [[ -n "$CLUSTER_MAP_NPZ" ]]; then
  MAP_ARGS=(--moe_cluster_map_npz "$CLUSTER_MAP_NPZ")
fi
echo "[smoke] run_id=$RUN_ID"
"$PY" tools/bench_jax_esmc.py \
  --size esmc-300m \
  --distill_manifest "$TRAIN_MANIFEST" \
  --distill_val_manifest "$VAL_MANIFEST" \
  --distill_cluster_sidecar_dir "$TRAIN_SIDECAR" \
  --distill_val_cluster_sidecar_dir "$VAL_SIDECAR" \
  --val_every "$VAL_EVERY" \
  --val_batches "$VAL_BATCHES" \
  --distill_combine_batches "$COMBINE" \
  --val_distill_combine_batches "$VAL_COMBINE" \
  --distill_split_batch_size 12 \
  --distill_temperature 2.0 \
  --distill_weight 1.0 \
  --hard_ce_weight 0.5 \
  --init_checkpoint "$INIT_NPZ" \
  --init_checkpoint_source esmc-300m-2024-12-upstream \
  --init_scheme torch_default \
  --batch_size 12 \
  --seq_len 512 \
  --dtype bf16 \
  --attention cudnn \
  --remat \
  --optimizer adamw \
  --lr "$LR" \
  --weight_decay 0.1 \
  --no_weight_decay_embeddings \
  --grad_clip 1.0 \
  --lr_schedule wsd \
  --lr_decay_frac 0.1 \
  --lr_min_frac 0.1 \
  --lr_warmup_steps 1000 \
  --lr_total_steps 100000000 \
  --lr_warmup_tokens 2500000 \
  --lr_total_tokens 1249083846 \
  --steps "$STEPS" \
  --warmup_steps "$WARMUP_STEPS" \
  --log_every 1 \
  --runs_dir "$RUNS_DIR" \
  --run_id "$RUN_ID" \
  --moe_num_experts "$EXPERTS" \
  --moe_top_k 1 \
  --moe_routing switch_top1 \
  --moe_layers "$LAYERS" \
  --moe_capacity_factor "$CAPACITY" \
  --moe_perturb_factor "$PERTURB" \
  --moe_load_balance_weight 0.01 \
  --moe_router_noise "$ROUTER_NOISE" \
  --moe_cluster_routing oracle_token \
  "${MAP_ARGS[@]}" \
  --moe_cluster_router_ce_weight "$ROUTER_CE" \
  --json_out "$LOG_DIR/${RUN_ID}.summary.json" \
  2>&1 | tee "$LOG_DIR/${RUN_ID}.log"

echo "[smoke] done run=${RUNS_DIR}/${RUN_ID}"
