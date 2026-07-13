#!/usr/bin/env bash
set -euo pipefail

# --------------------------- knobs (override via env) ------------------------
REPO=/home/jovyan/users/glazkov/omni-dreams-mv
POSTTRAIN="$REPO/post-training"
DATA_ROOT="/home/jovyan/datasets/autonomous_vision/omnidreams_mv/av2"
NPROC="${NPROC:-8}"                                # number of GPUs
GPUS="${GPUS:-$(seq -s, 0 $((NPROC-1)))}"          # which GPUs (default 0..NPROC-1)
FSDP_SHARD="${FSDP_SHARD:-$NPROC}"
CP="${CP:-8}"
MASTER_PORT="${MASTER_PORT:-12365}"
MAX_ITER="${MAX_ITER:-150000}"                     # config default is 150k
# Persistent output root (NOT /tmp — /tmp is wiped on container restart!)
export IMAGINAIRE_OUTPUT_ROOT="${IMAGINAIRE_OUTPUT_ROOT:-$REPO/outputs}"

EXP=mv_1a_view_emb_cosmos2_2B_3frontal
CONFIG=omnidreams/_src/omnidreams/configs/causal_cosmos2_multiview/config.py
LOGDIR="$IMAGINAIRE_OUTPUT_ROOT/_launch_logs"
LOG="$LOGDIR/${EXP}_$(date +%Y%m%d_%H%M%S).log"

# ------------------------------- setup ---------------------------------------
cd "$POSTTRAIN"
mkdir -p "$LOGDIR"

echo "[setup] repo=$REPO  nproc=$NPROC gpus=$GPUS  fsdp=$FSDP_SHARD cp=$CP"
echo "[setup] output_root=$IMAGINAIRE_OUTPUT_ROOT"
echo "[setup] data_root=$DATA_ROOT"
echo "[setup] log=$LOG"

# --------------------------------- run ---------------------------------------
# HF_HUB_OFFLINE=1 : everything needed is cached → no network, no lock waits.
# COSMOS_INTERNAL=0: resolve checkpoints via HuggingFace (not internal S3).
echo "[run] launching full training of $EXP ..."
CUDA_VISIBLE_DEVICES="$GPUS" \
COSMOS_INTERNAL=0 HF_HUB_OFFLINE=0 TOKENIZERS_PARALLELISM=false \
torchrun --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" -m scripts.train \
  --config="$CONFIG" \
  -- experiment="$EXP" \
     dataloader_train.data_root="$DATA_ROOT" \
     dataloader_val.data_root="$DATA_ROOT" \
     model.config.fsdp_shard_size="$FSDP_SHARD" \
     model_parallel.context_parallel_size="$CP" \
     trainer.max_iter="$MAX_ITER" \
  > "$LOG" 2>&1 &
