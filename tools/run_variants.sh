#!/usr/bin/env bash
# Variant queue for the AdamW base experiment set. Launched ONLY after the base run
# has completed and been confirmed to descend (gating is intentional).
#
# Runs sequentially (one GPU). All share the base recipe: gemma-letterinit / matched-e2b /
# AdamW / eff-batch 256 (micro 16 x accum 16) / lr 1.386e-3 (= 3e-4*sqrt(256/12)) /
# warmup 200 / 4000 optimizer steps / 15% pure-[MASK] (except m30) / num_workers 0.
# `python -u` => unbuffered stdout so logs/queue/*.log is LIVE (the block-buffering trap that
# made the base run look hung). The dashboard metrics.jsonl is the authoritative progress signal.
#
# Cluster experiment is a self-contained pair on uniref90_clustered (corpus held fixed):
#   clust32x8  = homologs grouped in a batch (32 clusters x 8 members)
#   clust256x1 = CONTROL: same cluster-uniform marginal, homologs scattered (256 x 1)
# => clust32x8 vs clust256x1 isolates batch STRUCTURE (identical per-sequence frequencies).
# Each run is independent: a failure in one is logged and the next still runs.
set -u
cd /home/cyrus/projects/protein-lm
PY=/home/cyrus/miniconda3/envs/ml/bin/python
mkdir -p logs/queue

COMMON=(--arm gemma-letterinit --size matched-e2b --optimizer adamw --lr 1.386e-3
        --batch_size 16 --grad_accum 16 --max_len 512 --mask_strategy mask
        --steps 4000 --warmup 200 --log_every 20 --num_workers 0 --eval --seed 0
        --attn_impl sdpa --ckpt_every 200)
CLUST=/home/cyrus/data/protein/packed/uniref90_clustered
FULL=/home/cyrus/data/protein/packed/uniref50_full

run () {  # $1 = log name, rest = extra args
    local name="$1"; shift
    echo "[queue] $(date '+%F %T') START $name"
    PYTHONPATH=src "$PY" -u src/train.py "${COMMON[@]}" "$@" > "logs/queue/$name.log" 2>&1
    echo "[queue] $(date '+%F %T') $name exit=$?"
}

run clust32x8  --loader clustered --data "$CLUST" --members_per_cluster 8 --min_members 8 --mask_rate 0.15
run clust256x1 --loader clustered --data "$CLUST" --members_per_cluster 1 --min_members 8 --mask_rate 0.15
run m30        --loader packed    --data "$FULL"  --mask_rate 0.30
echo "[queue] $(date '+%F %T') DONE"
