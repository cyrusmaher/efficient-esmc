#!/usr/bin/env bash
# Muon + Gemma-letterinit + 30% pure-[MASK].
#
# Batch-size schedule:
#   steps [0, 2000): micro-batch 16
#   steps [2000, end): micro-batch 128
#
# This uses gradient checkpointing instead of gradient accumulation. The LR schedule is one
# continuous 10k-step schedule; only the DataLoader batch size changes at step 2000.
set -euo pipefail

cd /home/cyrus/projects/protein-lm
PY=/home/cyrus/miniconda3/envs/ml/bin/python
mkdir -p logs/queue

PYTHONPATH=src "$PY" -u src/train.py \
  --arm gemma-letterinit --size matched-e2b --loader packed \
  --data /home/cyrus/data/protein/packed/uniref50_full \
  --optimizer muon --muon_lr 0.02 --adamw_lr 3e-4 \
  --batch_size 128 --batch_warmup_size 16 --batch_warmup_steps 2000 \
  --grad_accum 1 --grad_checkpoint \
  --max_len 512 --mask_rate 0.30 --mask_strategy mask \
  --steps 10000 --warmup 200 --log_every 20 --num_workers 0 \
  --eval --seed 0 --attn_impl sdpa --ckpt_every 1000 \
  > logs/queue/muon-m30-b128-bw16.log 2>&1
