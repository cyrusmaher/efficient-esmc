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
EVAL_BATCHES="${SPECIALIST_EVAL_BATCHES:-256}"
LOG_DIR="${SPECIALIST_LOG_DIR:-${REPO}/logs}"
REQUIRE_POWER_LIMIT_W="${SPECIALIST_REQUIRE_POWER_LIMIT_W:-300}"

cd "$REPO"
mkdir -p "$LOG_DIR"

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

OUT="${SPECIALIST_EVAL_JSON:-${LOG_DIR}/dense-300m-specialist-slice-e${EXPERT_ID}-baseline-val${EVAL_BATCHES}-20260701.json}"

"$PY" tools/bench_jax_esmc.py \
  --size esmc-300m \
  --distill_manifest "$TRAIN_MANIFEST" \
  --distill_val_manifest "$VAL_MANIFEST" \
  --distill_cluster_sidecar_dir "$TRAIN_SIDECAR" \
  --distill_val_cluster_sidecar_dir "$VAL_SIDECAR" \
  --distill_filter_cluster_map_npz "$CLUSTER_MAP_NPZ" \
  --distill_filter_expert_id "$EXPERT_ID" \
  --val_every 1 \
  --val_batches 1 \
  --eval_baseline_json "$OUT" \
  --eval_baseline_batches "$EVAL_BATCHES" \
  --distill_combine_batches 1 \
  --val_distill_combine_batches 1 \
  --distill_split_batch_size 12 \
  --distill_temperature 2.0 \
  --distill_weight 1.0 \
  --hard_ce_weight 0.5 \
  --init_checkpoint "$INIT_NPZ" \
  --init_checkpoint_source esmc-300m-2024-12-upstream \
  --init_checkpoint_format dense \
  --init_scheme torch_default \
  --batch_size 12 \
  --seq_len 512 \
  --dtype bf16 \
  --attention cudnn \
  --remat \
  --optimizer adamw \
  --lr 1e-5 \
  --weight_decay 0.1 \
  --no_weight_decay_embeddings \
  --grad_clip 1.0 \
  --lr_schedule wsd \
  --lr_warmup_tokens 2500000 \
  --lr_total_tokens 1249083846 \
  --steps 1 \
  --warmup_steps 1

echo "[eval] wrote $OUT"
