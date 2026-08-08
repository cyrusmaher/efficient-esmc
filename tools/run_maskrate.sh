#!/usr/bin/env bash
# Mask-rate experiment: 15% vs 30% pure-[MASK], matched bs16 baseline config, one knob = mask_rate.
# Both run to 10k steps with full cosine LR decay so they SETTLE (the earlier bs16 run was killed
# unsettled). Compare via fixed-rate val scoring (tools/val_eval.py @15%), NOT raw loss — 15% and
# 30% are different loss scales. Sequential on one GPU. python -u => live logs.
set -u
cd /home/cyrus/projects/protein-lm
PY=/home/cyrus/miniconda3/envs/ml/bin/python
mkdir -p logs/queue
COMMON=(--arm gemma-letterinit --size matched-e2b --loader packed
        --data /home/cyrus/data/protein/packed/uniref50_full
        --optimizer adamw --lr 3.464e-4 --batch_size 16 --grad_accum 1
        --max_len 512 --mask_strategy mask --steps 10000 --warmup 200
        --log_every 20 --num_workers 0 --eval --seed 0 --attn_impl sdpa --ckpt_every 1000)
run () { local name="$1"; shift
    echo "[queue] $(date '+%F %T') START $name"
    PYTHONPATH=src "$PY" -u src/train.py "${COMMON[@]}" "$@" > "logs/queue/$name.log" 2>&1
    echo "[queue] $(date '+%F %T') $name exit=$?"; }

run m15-bs16 --mask_rate 0.15
run m30-bs16 --mask_rate 0.30
echo "[queue] $(date '+%F %T') DONE — score both: tools/val_eval.py <ckpt> (fixed 15% val)"
