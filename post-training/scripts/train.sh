#!/usr/bin/env bash

set -euo pipefail

#   1a       -> mv_1a_view_emb_cosmos2_2B_3frontal            (view embeddings; init from base)
#   1b       -> mv_1b_crossview_cosmos2_2B_3frontal           (cross-view attention; resumes 1a)
#   1c_93f   -> mv_1c_hdmap_teacher_cosmos2_2B_3frontal_93f   (HD-map teacher 93f; resumes 1b)
#   1c_153f  -> mv_1c_hdmap_teacher_cosmos2_2B_3frontal_153f  (long-context teacher, AV2-sized; resumes 1c_93f)
#   1c_189f  -> mv_1c_hdmap_teacher_cosmos2_2B_3frontal_189f  (paper's 189f teacher; needs clips >=189 frames)
#   2a_a     -> mv_2a_causal_df_chunk2_cosmos2_2B_3frontal    (causal student, no control; resumes 1b)
#   2a_b     -> mv_2a_causal_df_chunk2_hdmap_cosmos2_2B_3frontal (causal student + control; resumes 2a_a)
#   l0_short -> mv_l0_sf_dmd_chunk2_hdmap_3frontal_shortteacher  (SF+DMD; 2a_b + 1c_93f teacher)
#   l0_long_153f -> mv_l0_sf_dmd_chunk2_hdmap_3frontal_longteacher_153f (SF+DMD; l0_short + 1c_153f teacher; AV2)
#   l0_long  -> mv_l0_sf_dmd_chunk2_hdmap_3frontal_longteacher   (SF+DMD; l0_short + 1c_189f teacher)

BASE=/home/jovyan/users/glazkov
source "$BASE/.bashrc"

REPO="$BASE/omni-dreams-mv"
POSTTRAIN="$REPO/post-training"

MV_CONFIG="omnidreams/_src/omnidreams/configs/causal_cosmos2_multiview/config.py"
SF_CONFIG="omnidreams/_src/omnidreams/configs/self_forcing/config.py"

# ------------------------------- stage select --------------------------------
STAGE="${1:-${STAGE:-1a}}"

CONFIG="$MV_CONFIG"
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

# ------------------------------- knobs ---------------------------------------
MOCK="${MOCK:-0}"

DATA_ROOT="${DATA_ROOT:-/home/jovyan/datasets/autonomous_vision/omnidreams_mv/av2}"
NPROC="${NPROC:-8}"
MASTER_PORT="${MASTER_PORT:-12347}"

export IMAGINAIRE_OUTPUT_ROOT="${IMAGINAIRE_OUTPUT_ROOT:-$REPO/outputs}"
export HF_HOME="$BASE/.cache/huggingface"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"
export OMNI_CACHE_DIR="$BASE/.cache/omni-dreams"

FSDP_SHARD="${FSDP_SHARD:-8}"
CP="${CP:-1}"

RES_H="${RES_H:-704}"; RES_W="${RES_W:-1280}"
FPS_DS="${FPS_DS:-1}"
REPEAT="${REPEAT:-10}"
MAX_ITER="${MAX_ITER:-10000}"
SAVE_ITER="${SAVE_ITER:-1000}"
RUN_VALIDATION="${RUN_VALIDATION:-False}"

# --------------------------- mock (smoke) profile ----------------------------
# One GPU, low resolution, two iterations, checkpoint saved at the last iteration
# so the next stage has a parent to resume from. Job names get a _mock suffix to
# keep smoke checkpoints out of the real training tree.
MOCK_SUFFIX=""
if [ "$MOCK" = "1" ]; then
  MOCK_SUFFIX="_mock"
  DATA_ROOT="${DATA_ROOT_MOCK:-$REPO/data}"
  NPROC=1; FSDP_SHARD=1; CP=1
  RES_H="${RES_H_MOCK:-256}"; RES_W="${RES_W_MOCK:-448}"
  MAX_ITER="${MAX_ITER_MOCK:-2}"
  SAVE_ITER="${SAVE_ITER_MOCK:-2}"
  RUN_VALIDATION=False
fi

JOB_NAME="${JOB_NAME:-${EXP}${MOCK_SUFFIX}}"
EXTRA_OVERRIDES=()
if [ "$MOCK" = "1" ] && [ "${STAGE#l0}" != "$STAGE" ]; then
  EXTRA_OVERRIDES+=("model.config.keep_original_net_dtype=False")
fi


if [ "$MOCK" = "1" ]; then
  MOCK_ITER="${MOCK_ITER:-iter_$(printf '%09d' "$MAX_ITER")}"
  _jobs="$IMAGINAIRE_OUTPUT_ROOT/cosmos_v2_causal_av/omnidreams_mv"
  _sf_jobs="$IMAGINAIRE_OUTPUT_ROOT/cosmos_diffusion_v2/omnidreams_mv"
  _mock_ckpt() { echo "$_jobs/${1}_mock/checkpoints/$MOCK_ITER"; }
  _sf_mock_ckpt() { echo "$_sf_jobs/${1}_mock/checkpoints/$MOCK_ITER"; }
  export MV_CKPT_STAGE_1A="${MV_CKPT_STAGE_1A:-$(_mock_ckpt mv_1a_view_emb_cosmos2_2B_3frontal)}"
  export MV_CKPT_STAGE_1B="${MV_CKPT_STAGE_1B:-$(_mock_ckpt mv_1b_crossview_cosmos2_2B_3frontal)}"
  export MV_CKPT_STAGE_1C_93F="${MV_CKPT_STAGE_1C_93F:-$(_mock_ckpt mv_1c_hdmap_teacher_cosmos2_2B_3frontal_93f)}"
  export MV_CKPT_STAGE_1C_153F="${MV_CKPT_STAGE_1C_153F:-$(_mock_ckpt mv_1c_hdmap_teacher_cosmos2_2B_3frontal_153f)}"
  export MV_CKPT_STAGE_1C_189F="${MV_CKPT_STAGE_1C_189F:-$(_mock_ckpt mv_1c_hdmap_teacher_cosmos2_2B_3frontal_189f)}"
  export MV_CKPT_STAGE_2A_PHASEA="${MV_CKPT_STAGE_2A_PHASEA:-$(_mock_ckpt mv_2a_causal_df_chunk2_cosmos2_2B_3frontal)}"
  export MV_CKPT_STAGE_2A_PHASEB="${MV_CKPT_STAGE_2A_PHASEB:-$(_mock_ckpt mv_2a_causal_df_chunk2_hdmap_cosmos2_2B_3frontal)}"
  export MV_CKPT_STAGE_L0A="${MV_CKPT_STAGE_L0A:-$(_sf_mock_ckpt mv_l0_sf_dmd_chunk2_hdmap_3frontal_shortteacher)}"
else
  _jobs="$IMAGINAIRE_OUTPUT_ROOT/cosmos_v2_causal_av/omnidreams_mv"
  _sf_jobs="$IMAGINAIRE_OUTPUT_ROOT/cosmos_diffusion_v2/omnidreams_mv"
  export MV_CKPT_STAGE_1A="$REPO/outputs/cosmos_v2_causal_av/omnidreams_mv/mv_1a_view_emb_cosmos2_2B_3frontal/checkpoints/iter_000005000"
  export MV_CKPT_STAGE_1B="${MV_CKPT_STAGE_1B:-}"
  export MV_CKPT_STAGE_1C_93F="${MV_CKPT_STAGE_1C_93F:-}"
  export MV_CKPT_STAGE_1C_153F="${MV_CKPT_STAGE_1C_153F:-}"
  export MV_CKPT_STAGE_1C_189F="${MV_CKPT_STAGE_1C_189F:-}"
  export MV_CKPT_STAGE_2A_PHASEA="${MV_CKPT_STAGE_2A_PHASEA:-}"
  export MV_CKPT_STAGE_2A_PHASEB="${MV_CKPT_STAGE_2A_PHASEB:-}"
  export MV_CKPT_STAGE_L0A="${MV_CKPT_STAGE_L0A:-}"
fi

case "$STAGE" in
  1a)              NEED=() ;;
  1b)              NEED=(MV_CKPT_STAGE_1A) ;;
  1c|1c_93f)       NEED=(MV_CKPT_STAGE_1B) ;;
  1c_153f|1c_189f) NEED=(MV_CKPT_STAGE_1C_93F) ;;
  2a_a)            NEED=(MV_CKPT_STAGE_1B) ;;
  2a_b)            NEED=(MV_CKPT_STAGE_2A_PHASEA) ;;
  l0_short)        NEED=(MV_CKPT_STAGE_2A_PHASEB MV_CKPT_STAGE_1C_93F) ;;
  l0_long_153f)    NEED=(MV_CKPT_STAGE_L0A MV_CKPT_STAGE_1C_153F) ;;
  l0_long)         NEED=(MV_CKPT_STAGE_L0A MV_CKPT_STAGE_1C_189F) ;;
esac
for v in ${NEED[@]+"${NEED[@]}"}; do
  [ -n "${!v:-}" ] || { echo "$v is not set: stage $STAGE resumes from it" >&2; exit 1; }
done

WRAP="$POSTTRAIN/scripts/triton_per_rank_wrap.sh"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"

cd "$POSTTRAIN"
source ".venv/bin/activate"

export MASTER_ADDR="127.0.0.1"
export TOKENIZERS_PARALLELISM=false
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-1800}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export COSMOS_INTERNAL=0
export NVTE_FUSED_ATTN=0

# -------------------------------- launch -------------------------------------
python -m torch.distributed.run \
  --nnodes=1 --node-rank=0 \
  --nproc_per_node="$NPROC" \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  --no-python "$WRAP" python -m scripts.train \
  --config="$CONFIG" \
  -- experiment="$EXP" \
     "job.name=$JOB_NAME" \
     dataloader_train.data_root="$DATA_ROOT/train" \
     dataloader_val.data_root="$DATA_ROOT/val" \
     model.config.fsdp_shard_size="$FSDP_SHARD" \
     model_parallel.context_parallel_size="$CP" \
     "dataloader_train.augmentation_config.resolution_hw=[${RES_H},${RES_W}]" \
     "dataloader_train.augmentation_config.fps_downsample_factor=$FPS_DS" \
     "dataloader_train.repeat_factor=$REPEAT" \
     "trainer.max_iter=$MAX_ITER" \
     "trainer.run_validation=$RUN_VALIDATION" \
     "trainer.run_validation_on_start=$RUN_VALIDATION" \
     "checkpoint.save_iter=$SAVE_ITER" \
     ${EXTRA_OVERRIDES[@]+"${EXTRA_OVERRIDES[@]}"}
