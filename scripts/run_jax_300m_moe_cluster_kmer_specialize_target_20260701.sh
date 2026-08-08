#!/usr/bin/env bash
set -euo pipefail

REPO="/home/cyrus/projects/protein-lm"
PY="${PROTEIN_LM_JAX_PYTHON:-${REPO}/.venv/jax-bench/bin/python}"
TRAIN_MANIFEST="${MOE_TRAIN_MANIFEST:-/home/cyrus/data/protein/distill/esmc6b/train-b12x250000-bert15-20260620/manifest.jsonl}"
VAL_MANIFEST="${MOE_VAL_MANIFEST:-/home/cyrus/data/protein/distill/esmc6b/val-b12x4096-bert15-seed123-20260620/manifest.jsonl}"
TRAIN_SIDECAR="${MOE_TRAIN_CLUSTER_SIDECAR_DIR:-/home/cyrus/data/protein/distill/esmc6b/train-b12x250000-bert15-20260620-cluster-sidecar}"
VAL_SIDECAR="${MOE_VAL_CLUSTER_SIDECAR_DIR:-/home/cyrus/data/protein/distill/esmc6b/val-b12x4096-bert15-seed123-20260620-cluster-sidecar}"
CLUSTER_MAP_NPZ="${MOE_CLUSTER_MAP_NPZ:-/home/cyrus/data/protein/distill/esmc6b/cluster-maps/kmer-minimizer-e2-m4096-k5-trainval-20260701.npz}"
INIT_NPZ="${MOE_INIT_NPZ:-/home/cyrus/data/protein/checkpoints/esmc-300m-2024-12-jax.npz}"
INIT_FORMAT="${MOE_INIT_CHECKPOINT_FORMAT:-dense}"
INIT_SOURCE="${MOE_INIT_CHECKPOINT_SOURCE:-esmc-300m-2024-12-upstream}"
STAMP="${MOE_STAMP:-$(date +%Y%m%d-%H%M%S)}"
RUNS_DIR="${MOE_RUNS_DIR:-${REPO}/runs}"
LOG_DIR="${MOE_LOG_DIR:-${REPO}/logs}"

STEPS="${MOE_TARGET_STEPS:-20000}"
VAL_EVERY="${MOE_TARGET_VAL_EVERY:-250}"
VAL_BATCHES="${MOE_TARGET_VAL_BATCHES:-64}"
TIME_LIMIT_S="${MOE_TARGET_TIME_LIMIT_S:-14400}"
COMBINE="${MOE_COMBINE:-1}"
LR="${MOE_LR:-1e-5}"
CAPACITY="${MOE_CAPACITY_FACTOR:-2.0}"
PERTURB="${MOE_PERTURB_FACTOR:-0.01}"
ROUTER_CE="${MOE_CLUSTER_ROUTER_CE_WEIGHT:-0.1}"
ROUTER_NOISE="${MOE_ROUTER_NOISE:-0.0}"
TRAINABLE_SCOPE="${MOE_TRAINABLE_SCOPE:-moe}"
EARLY_STOP_PATIENCE="${MOE_EARLY_STOP_PATIENCE_VALS:-8}"
EARLY_STOP_MIN_DELTA="${MOE_EARLY_STOP_MIN_DELTA:-0.0002}"
EARLY_STOP_WARMUP_STEPS="${MOE_EARLY_STOP_WARMUP_STEPS:-1000}"
REQUIRE_POWER_LIMIT_W="${MOE_REQUIRE_POWER_LIMIT_W:-300}"
EXPECTED_FIRST_BATCH="${MOE_EXPECTED_FIRST_BATCH_SHA256:-40af42be5979870dfa9cce480030c5f204a31e33fcd13c44f72d3908452bdcd0}"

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

RUN_ID="${MOE_TARGET_RUN_ID:-moe-300m-e2-last8-cluster-kmer-specialize-${TRAINABLE_SCOPE}-esmc6b-${STAMP}}"
LOG="$LOG_DIR/${RUN_ID}.log"
JSON="$LOG_DIR/${RUN_ID}.summary.json"

CMD=(
  "$PY" tools/bench_jax_esmc.py
  --size esmc-300m
  --distill_manifest "$TRAIN_MANIFEST"
  --distill_val_manifest "$VAL_MANIFEST"
  --distill_cluster_sidecar_dir "$TRAIN_SIDECAR"
  --distill_val_cluster_sidecar_dir "$VAL_SIDECAR"
  --val_every "$VAL_EVERY"
  --val_batches "$VAL_BATCHES"
  --early_stop_patience_vals "$EARLY_STOP_PATIENCE"
  --early_stop_min_delta "$EARLY_STOP_MIN_DELTA"
  --early_stop_warmup_steps "$EARLY_STOP_WARMUP_STEPS"
  --early_stop_metric val_loss
  --distill_combine_batches "$COMBINE"
  --val_distill_combine_batches "$COMBINE"
  --distill_split_batch_size 12
  --distill_temperature 2.0
  --distill_weight 1.0
  --hard_ce_weight 0.5
  --init_checkpoint "$INIT_NPZ"
  --init_checkpoint_source "$INIT_SOURCE"
  --init_checkpoint_format "$INIT_FORMAT"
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
  --trainable_scope "$TRAINABLE_SCOPE"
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
  --ckpt_every "$VAL_EVERY"
  --expected_first_batch_sha256 "$EXPECTED_FIRST_BATCH"
  --moe_num_experts 2
  --moe_top_k 1
  --moe_routing switch_top1
  --moe_layers last8
  --moe_capacity_factor "$CAPACITY"
  --moe_perturb_factor "$PERTURB"
  --moe_load_balance_weight 0.01
  --moe_router_noise "$ROUTER_NOISE"
  --moe_cluster_routing oracle_token
  --moe_cluster_map_npz "$CLUSTER_MAP_NPZ"
  --moe_cluster_router_ce_weight "$ROUTER_CE"
  --run_id "$RUN_ID"
  --json_out "$JSON"
)

echo "[launch] ${CMD[*]}" | tee "$LOG"
setsid "${CMD[@]}" >> "$LOG" 2>&1 < /dev/null &
PID=$!
echo "[launch] pid=$PID run_id=$RUN_ID log=$LOG json=$JSON"
echo "[launch] dashboard run dir: $RUNS_DIR/$RUN_ID"
