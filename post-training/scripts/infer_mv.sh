#!/usr/bin/env bash

set -euo pipefail

BASE=/home/jovyan/users/glazkov
source "$BASE/.bashrc"

# ------------------------------- knobs ---------------------------------------
STAGE="${1:-${STAGE:-1a}}"
case "$STAGE" in
  1a)        EXP="mv_1a_view_emb_cosmos2_2B_3frontal" ;;
  1b)        EXP="mv_1b_crossview_cosmos2_2B_3frontal" ;;
  1c|1c_93f) EXP="mv_1c_hdmap_teacher_cosmos2_2B_3frontal_93f" ;;
  1c_153f)   EXP="mv_1c_hdmap_teacher_cosmos2_2B_3frontal_153f" ;;
  1c_189f)   EXP="mv_1c_hdmap_teacher_cosmos2_2B_3frontal_189f" ;;
  2a_a)      EXP="mv_2a_causal_df_chunk2_cosmos2_2B_3frontal" ;;
  2a_b)      EXP="mv_2a_causal_df_chunk2_hdmap_cosmos2_2B_3frontal" ;;
  l0_short)  EXP="mv_l0_sf_dmd_chunk2_hdmap_3frontal_shortteacher"; CONFIG="$SF_CONFIG" ;;
  l0_long_153f) EXP="mv_l0_sf_dmd_chunk2_hdmap_3frontal_longteacher_153f"; CONFIG="$SF_CONFIG" ;;
  l0_long)   EXP="mv_l0_sf_dmd_chunk2_hdmap_3frontal_longteacher";  CONFIG="$SF_CONFIG" ;;
  *)
    echo "Unknown stage '$STAGE'. Choose one of:" >&2
    echo "  1a | 1b | 1c_93f | 1c_153f | 1c_189f | 2a_a | 2a_b | l0_short | l0_long_153f | l0_long" >&2
    exit 1
    ;;
esac


REPO="$BASE/omni-dreams-mv"
POSTTRAIN="$REPO/post-training"
ITER_STR="iter_000005000"
CKPT="${CKPT:-$REPO/outputs/cosmos_v2_causal_av/omnidreams_mv/$EXP/checkpoints/$ITER_STR/model}"
# CKPT="$REPO/outputs/cosmos_v2_causal_av/omnidreams_mv/mv_1a_view_emb_cosmos2_2B_3frontal/checkpoints/$ITER_STR/model"
# CKPT="/home/jovyan/users/glazkov/.cache/huggingface/hub/models--nvidia--Cosmos-Predict2.5-2B/snapshots/15a82a2ec231bc318692aa0456a36537c806e7d4/base/pre-trained/d20b7120-df3e-4911-919d-db6e08bad31c_ema_bf16.pt"
DATA_ROOT="${DATA_ROOT:-/home/jovyan/datasets/autonomous_vision/omnidreams_mv/av2/val}"
CONFIG="${CONFIG:-omnidreams/_src/omnidreams/configs/causal_cosmos2_multiview/config.py}"
WRAP="$POSTTRAIN/scripts/triton_per_rank_wrap.sh"

NPROC="${NPROC:-8}"
CP="${CP:-8}"
MASTER_PORT="${MASTER_PORT:-12348}"

# Generation params
GUIDANCE="${GUIDANCE:-1.5}"
NUM_STEPS="${NUM_STEPS:-35}"
NUM_COND="${NUM_COND:-1}"
FPS="${FPS:-10}"
SEED="${SEED:-1}"
MAX_SAMPLES="${MAX_SAMPLES:-1}"
SAVE_ROOT="${SAVE_ROOT:-$POSTTRAIN/results/$EXP/numcond${NUM_COND}_guidance${GUIDANCE}_${ITER_STR}}"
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
