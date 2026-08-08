#!/usr/bin/env bash
set -euo pipefail

cd /home/cyrus/projects/protein-lm
mkdir -p logs

STAMP=${STAMP:-$(date +%Y%m%d-%H%M%S)}
echo "[pair] start $(date -Is) stamp=${STAMP}"

echo "[pair] PyTorch ESMC-library control $(date -Is)"
STAMP="${STAMP}" ./scripts/run_pytorch_distill_combine2_30m_tokenlr_gpt2init_20260620.sh

echo "[pair] JAX control $(date -Is)"
STAMP="${STAMP}" ./scripts/run_jax_distill_combine2_30m_tokenlr_gpt2init_20260620.sh

echo "[pair] complete $(date -Is)"
