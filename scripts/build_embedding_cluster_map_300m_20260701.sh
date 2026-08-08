#!/usr/bin/env bash
set -euo pipefail

REPO="/home/cyrus/projects/protein-lm"
PY="${PROTEIN_LM_JAX_PYTHON:-${REPO}/.venv/jax-bench/bin/python}"
TRAIN_MANIFEST="${EMBED_CLUSTER_TRAIN_MANIFEST:-/home/cyrus/data/protein/distill/esmc6b/train-b12x250000-bert15-20260620/manifest.jsonl}"
VAL_MANIFEST="${EMBED_CLUSTER_VAL_MANIFEST:-/home/cyrus/data/protein/distill/esmc6b/val-b12x4096-bert15-seed123-20260620/manifest.jsonl}"
TRAIN_SIDECAR="${EMBED_CLUSTER_TRAIN_SIDECAR:-/home/cyrus/data/protein/distill/esmc6b/train-b12x250000-bert15-20260620-cluster-sidecar}"
VAL_SIDECAR="${EMBED_CLUSTER_VAL_SIDECAR:-/home/cyrus/data/protein/distill/esmc6b/val-b12x4096-bert15-seed123-20260620-cluster-sidecar}"
INIT_NPZ="${EMBED_CLUSTER_INIT_NPZ:-/home/cyrus/data/protein/checkpoints/esmc-300m-2024-12-jax.npz}"
OUT_DIR="${EMBED_CLUSTER_OUT_DIR:-/home/cyrus/data/protein/distill/esmc6b/cluster-maps/embedding-300m-20260701}"
NUM_EXPERTS="${EMBED_CLUSTER_NUM_EXPERTS:-2}"
NUM_CENTROIDS="${EMBED_CLUSTER_NUM_CENTROIDS:-128}"
KMEANS_EPOCHS="${EMBED_CLUSTER_KMEANS_EPOCHS:-8}"
EMBED_BATCH_SIZE="${EMBED_CLUSTER_EMBED_BATCH_SIZE:-64}"
LIMIT_CLUSTERS="${EMBED_CLUSTER_LIMIT_CLUSTERS:-0}"
REQUIRE_POWER_LIMIT_W="${EMBED_CLUSTER_REQUIRE_POWER_LIMIT_W:-300}"

cd "$REPO"
mkdir -p "$OUT_DIR"

if [[ ! -x "$PY" ]]; then
  echo "[error] missing JAX python: $PY" >&2
  exit 1
fi
for path in "$TRAIN_MANIFEST" "$VAL_MANIFEST" "$TRAIN_SIDECAR/meta.json" \
            "$VAL_SIDECAR/meta.json" "$INIT_NPZ"; do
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

LIMIT_SUFFIX=""
LIMIT_ARGS=()
if [[ "$LIMIT_CLUSTERS" != "0" ]]; then
  LIMIT_SUFFIX="-limit${LIMIT_CLUSTERS}"
  LIMIT_ARGS=(--limit_clusters "$LIMIT_CLUSTERS")
fi

TRAIN_REPS="$OUT_DIR/train-representatives${LIMIT_SUFFIX}.npz"
VAL_REPS="$OUT_DIR/val-representatives${LIMIT_SUFFIX}.npz"
TRAIN_EMB="$OUT_DIR/train-embeddings-300m-meanresidue${LIMIT_SUFFIX}.npz"
VAL_EMB="$OUT_DIR/val-embeddings-300m-meanresidue${LIMIT_SUFFIX}.npz"
MAP_OUT="$OUT_DIR/embedding-300m-e${NUM_EXPERTS}-c${NUM_CENTROIDS}${LIMIT_SUFFIX}.npz"

"$PY" tools/collect_distill_cluster_representatives.py \
  --manifest "$TRAIN_MANIFEST" \
  --sidecar_dir "$TRAIN_SIDECAR" \
  --split train \
  --out_npz "$TRAIN_REPS" \
  --overwrite \
  "${LIMIT_ARGS[@]}"

"$PY" tools/collect_distill_cluster_representatives.py \
  --manifest "$VAL_MANIFEST" \
  --sidecar_dir "$VAL_SIDECAR" \
  --split val \
  --out_npz "$VAL_REPS" \
  --overwrite \
  "${LIMIT_ARGS[@]}"

"$PY" tools/bench_jax_esmc.py \
  --size esmc-300m \
  --init_checkpoint "$INIT_NPZ" \
  --init_checkpoint_source esmc-300m-2024-12-upstream \
  --init_checkpoint_format dense \
  --init_scheme torch_default \
  --batch_size "$EMBED_BATCH_SIZE" \
  --embed_batch_size "$EMBED_BATCH_SIZE" \
  --seq_len 512 \
  --dtype bf16 \
  --attention cudnn \
  --embed_reps_npz "$TRAIN_REPS" \
  --embed_out_npz "$TRAIN_EMB" \
  --embed_pool mean_residue \
  --embed_dtype float16 \
  --steps 1

"$PY" tools/bench_jax_esmc.py \
  --size esmc-300m \
  --init_checkpoint "$INIT_NPZ" \
  --init_checkpoint_source esmc-300m-2024-12-upstream \
  --init_checkpoint_format dense \
  --init_scheme torch_default \
  --batch_size "$EMBED_BATCH_SIZE" \
  --embed_batch_size "$EMBED_BATCH_SIZE" \
  --seq_len 512 \
  --dtype bf16 \
  --attention cudnn \
  --embed_reps_npz "$VAL_REPS" \
  --embed_out_npz "$VAL_EMB" \
  --embed_pool mean_residue \
  --embed_dtype float16 \
  --steps 1

"$PY" tools/build_embedding_cluster_expert_map.py \
  --train_embeddings "$TRAIN_EMB" \
  --val_embeddings "$VAL_EMB" \
  --out_npz "$MAP_OUT" \
  --num_experts "$NUM_EXPERTS" \
  --num_centroids "$NUM_CENTROIDS" \
  --epochs "$KMEANS_EPOCHS" \
  --overwrite

echo "[done] map=$MAP_OUT"
