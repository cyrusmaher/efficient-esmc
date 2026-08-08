#!/usr/bin/env bash
set -euo pipefail

REPO="/home/cyrus/projects/protein-lm"
BASE_SMOKE="${REPO}/scripts/run_jax_300m_dense_specialist_slice_smoke_20260701.sh"
CLUSTER_MAP_NPZ="${SPECIALIST_CLUSTER_MAP_NPZ:-/home/cyrus/data/protein/distill/esmc6b/cluster-maps/embedding-300m-20260701/embedding-300m-e2-c128.npz}"
EXPERT_ID="${SPECIALIST_EXPERT_ID:-1}"
RUNS_DIR="${SPECIALIST_RUNS_DIR:-${REPO}/runs_lrfinder}"
LOG_DIR="${SPECIALIST_LOG_DIR:-${REPO}/logs}"
STEPS="${SPECIALIST_SWEEP_STEPS:-5000}"
VAL_EVERY="${SPECIALIST_SWEEP_VAL_EVERY:-250}"
VAL_BATCHES="${SPECIALIST_SWEEP_VAL_BATCHES:-64}"
STAMP="${SPECIALIST_SWEEP_STAMP:-$(date +%Y%m%d-%H%M%S)}"

mkdir -p "$RUNS_DIR" "$LOG_DIR"

run_probe() {
  local lr="$1"
  local l2_sp="$2"
  local lr_label="${lr//./p}"
  lr_label="${lr_label//-/m}"
  local l2_label="${l2_sp//./p}"
  l2_label="${l2_label//-/m}"
  local run_id="probe-300m-specialist-embed-e${EXPERT_ID}-lr${lr_label}-l2sp${l2_label}-${STAMP}"
  echo "[probe] run_id=${run_id} lr=${lr} l2_sp=${l2_sp}"
  SPECIALIST_CLUSTER_MAP_NPZ="$CLUSTER_MAP_NPZ" \
  SPECIALIST_EXPERT_ID="$EXPERT_ID" \
  SPECIALIST_LR="$lr" \
  SPECIALIST_L2_SP_WEIGHT="$l2_sp" \
  SPECIALIST_RUNS_DIR="$RUNS_DIR" \
  SPECIALIST_LOG_DIR="$LOG_DIR" \
  SPECIALIST_SMOKE_STEPS="$STEPS" \
  SPECIALIST_SMOKE_VAL_EVERY="$VAL_EVERY" \
  SPECIALIST_SMOKE_VAL_BATCHES="$VAL_BATCHES" \
  SPECIALIST_CKPT_EVERY=0 \
  SPECIALIST_SAVE_BEST_CKPT=1 \
  SPECIALIST_SMOKE_RUN_ID="$run_id" \
    bash "$BASE_SMOKE"
}

run_probe "3e-6" "0"
run_probe "3e-6" "0.01"
run_probe "1e-6" "0"
run_probe "1e-6" "0.01"
