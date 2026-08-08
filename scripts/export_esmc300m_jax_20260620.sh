#!/usr/bin/env bash
set -euo pipefail

cd /home/cyrus/projects/protein-lm
mkdir -p /home/cyrus/data/protein/checkpoints

OUT=${OUT:-/home/cyrus/data/protein/checkpoints/esmc-300m-2024-12-jax.npz}

MPLCONFIGDIR=/tmp/matplotlib \
/home/cyrus/miniconda3/envs/protein-esm/bin/python tools/export_esmc_to_jax_npz.py \
  --model esmc-300m-2024-12 \
  --device cpu \
  --out "${OUT}"
