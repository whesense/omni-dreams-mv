#!/usr/bin/env bash

set -euo pipefail

BASE=/home/jovyan/users/glazkov
source "$BASE/.bashrc"

# ------------------------------- knobs ---------------------------------------
REPO="$BASE/omni-dreams-mv"
POSTTRAIN="$REPO/post-training"
ITER_STR="iter_000003000"
CKPT="${CKPT:-$REPO/outputs/cosmos_v2_causal_av/omnidreams_mv/mv_1b_crossview_cosmos2_2B_3frontal/checkpoints/$ITER_STR/model}"
# CKPT="/home/jovyan/users/glazkov/.cache/huggingface/hub/models--nvidia--Cosmos-Predict2.5-2B/snapshots/15a82a2ec231bc318692aa0456a36537c806e7d4/base/pre-trained/d20b7120-df3e-4911-919d-db6e08bad31c_ema_bf16.pt"
DATA_ROOT="${DATA_ROOT:-/home/jovyan/datasets/autonomous_vision/omnidreams_mv/av2/val}"

EXP="${EXP:-mv_1b_crossview_cosmos2_2B_3frontal}"
CONFIG="${CONFIG:-omnidreams/_src/omnidreams/configs/causal_cosmos2_multiview/config.py}"
WRAP="$POSTTRAIN/scripts/triton_per_rank_wrap.sh"

NPROC="${NPROC:-8}"
CP="${CP:-8}"
MASTER_PORT="${MASTER_PORT:-12348}"

# Generation params
GUIDANCE="${GUIDANCE:-3}"
NUM_STEPS="${NUM_STEPS:-35}"
NUM_COND="${NUM_COND:-1}"
FPS="${FPS:-10}"
SEED="${SEED:-1}"
MAX_SAMPLES="${MAX_SAMPLES:-1}"
SAVE_ROOT="${SAVE_ROOT:-$POSTTRAIN/results/mv_1b_${ITER_STR}}"
# SAVE_ROOT="$POSTTRAIN/results/mv_1a_base"

# ------------------------------ env ------------------------------------------
export HF_HOME="$BASE/.cache/huggingface"
export HF_TOKEN="${HF_TOKEN:-}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export OMNI_CACHE_DIR="$BASE/.cache/omni-dreams"
export COSMOS_INTERNAL=0
export TOKENIZERS_PARALLELISM=false
export NVTE_FUSED_ATTN=0

# single-node dist / NCCL
export MASTER_ADDR="127.0.0.1"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

cd "$POSTTRAIN"
source ".venv/bin/activate"

# -------------------------------- launch -------------------------------------
PYTHONPATH=. python -m torch.distributed.run \
  --nnodes=1 --node-rank=0 \
  --nproc_per_node="$NPROC" \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  --no-python "$WRAP" python -m scripts.infer_mv \
    --experiment "$EXP" \
    --config_file "$CONFIG" \
    --ckpt_path "$CKPT" \
    --context_parallel_size "$CP" \
    --num_conditional_frames "$NUM_COND" \
    --guidance "$GUIDANCE" \
    --num_steps "$NUM_STEPS" \
    --fps "$FPS" \
    --seed "$SEED" \
    --max_samples "$MAX_SAMPLES" \
    --save_output_for_viz \
    --save_root "$SAVE_ROOT" \
    -- dataloader_train.data_root="$DATA_ROOT"
