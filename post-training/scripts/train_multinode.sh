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
  1c_t)      EXP="mv_1c_temporal_crossview_cosmos2_2B_3frontal" ;;
  1c_td)     EXP="mv_1c_dual_temporal_crossview_cosmos2_2B_3frontal" ;;
  1c_sv1)    EXP="mv_1c_sv_crossview_mixcond_cosmos2_2B_3frontal" ;;
  1c_sv1_lrA) EXP="mv_1c_sv_crossview_mixcond_cvlr1e-4_cosmos2_2B_3frontal" ;;
  1c_sv1_lrB) EXP="mv_1c_sv_crossview_mixcond_cvlr3e-4_cosmos2_2B_3frontal" ;;
  1c_static) EXP="mv_1c_static_cosmos2_2B_3frontal" ;;
  1c_153f)   EXP="mv_1c_hdmap_teacher_cosmos2_2B_3frontal_153f" ;;
  1c_189f)   EXP="mv_1c_hdmap_teacher_cosmos2_2B_3frontal_189f" ;;
  2a_a)      EXP="mv_2a_causal_df_chunk2_cosmos2_2B_3frontal" ;;
  2a_b)      EXP="mv_2a_causal_df_chunk2_hdmap_cosmos2_2B_3frontal" ;;
  l0_short)  EXP="mv_l0_sf_dmd_chunk2_hdmap_3frontal_shortteacher"; CONFIG="$SF_CONFIG" ;;
  l0_long_153f) EXP="mv_l0_sf_dmd_chunk2_hdmap_3frontal_longteacher_153f"; CONFIG="$SF_CONFIG" ;;
  l0_long)   EXP="mv_l0_sf_dmd_chunk2_hdmap_3frontal_longteacher";  CONFIG="$SF_CONFIG" ;;
  *)
    echo "Unknown stage '$STAGE'. Choose one of:" >&2
    echo "  1a | 1b | 1c_93f | 1c_153f | 1c_189f | 1c_t | 1c_td | 1c_sv1 | 1c_sv1_lrA | 1c_sv1_lrB | 1c_static | 2a_a | 2a_b | l0_short | l0_long_153f | l0_long" >&2
    exit 1
    ;;
esac

# ------------------------------- knobs ---------------------------------------
# 1c_static trains on the MV clips aligned to the static renders
if [ "$STAGE" = "1c_static" ]; then DEFAULT_DATA_ROOT="/home/jovyan/datasets/autonomous_vision/omnidreams_mv/av2_static"; else DEFAULT_DATA_ROOT="/home/jovyan/datasets/autonomous_vision/omnidreams_mv/av2"; fi
DATA_ROOT="${DATA_ROOT:-$DEFAULT_DATA_ROOT}"
MASTER_PORT="${MASTER_PORT:-12347}"


if [ -z "${NPROC:-}" ]; then
  NPROC="$(nvidia-smi -L 2>/dev/null | wc -l || true)"
  [ "${NPROC:-0}" -ge 1 ] 2>/dev/null || NPROC=1
fi
NNODES="${NNODES:-${OMPI_COMM_WORLD_SIZE:-${WORLD_SIZE:-1}}}"
NODE_RANK="${NODE_RANK:-${OMPI_COMM_WORLD_RANK:-${RANK:-0}}}"
FSDP_SHARD="${FSDP_SHARD-8}"
CP="${CP-8}"

RES_H="${RES_H:-704}"; RES_W="${RES_W:-1280}"
FPS_DS="${FPS_DS:-1}"
REPEAT="${REPEAT:-10}"
MAX_ITER="${MAX_ITER:-10000}"
SAVE_ITER="${SAVE_ITER:-500}"
RUN_VALIDATION="${RUN_VALIDATION:-True}"
VALIDATION_ITER="${VALIDATION_ITER:-100}"
MAX_VAL_ITER="${MAX_VAL_ITER:-10}"
JOB_NAME="${JOB_NAME:-${EXP}${JOB_SUFFIX:-}}"
EXTRA_OVERRIDES=()
if [ -n "${EXTRA_ARGS:-}" ]; then
  EXTRA_OVERRIDES=($EXTRA_ARGS)
fi

export IMAGINAIRE_OUTPUT_ROOT="${IMAGINAIRE_OUTPUT_ROOT:-$REPO/outputs}"
export HF_HOME="$BASE/.cache/huggingface"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"
export OMNI_CACHE_DIR="$BASE/.cache/omni-dreams"

# --------------------------- checkpoint chain --------------------------------
export MV_CKPT_STAGE_1A="$REPO/outputs/cosmos_v2_causal_av/omnidreams_mv/mv_1a_view_emb_cosmos2_2B_3frontal/checkpoints/iter_000004000"
# "${MV_CKPT_STAGE_1A:-}"
export MV_CKPT_STAGE_1B="$REPO/outputs/cosmos_v2_causal_av/omnidreams_mv/mv_1b_crossview_cosmos2_2B_3frontal/checkpoints/iter_000010000"
# "${MV_CKPT_STAGE_1B:-}"export MV_CKPT_STAGE_1B="${MV_CKPT_STAGE_1B:-}"
export MV_CKPT_STAGE_1C_93F="${MV_CKPT_STAGE_1C_93F:-}"
export MV_CKPT_STAGE_1C_153F="${MV_CKPT_STAGE_1C_153F:-}"
export MV_CKPT_STAGE_1C_189F="${MV_CKPT_STAGE_1C_189F:-}"
export MV_CKPT_STAGE_2A_PHASEA="${MV_CKPT_STAGE_2A_PHASEA:-}"
export MV_CKPT_STAGE_2A_PHASEB="${MV_CKPT_STAGE_2A_PHASEB:-}"
export MV_CKPT_STAGE_L0A="${MV_CKPT_STAGE_L0A:-}"
# SV teacher fine-tuned with the static-recon hint (checkpoint dir iter_XXXXXXXXX)
export MV_CKPT_SV_STATIC="${MV_CKPT_SV_STATIC:-/home/jovyan/users/shirokov/omni-dreams-cache/imaginaire4-output/cosmos_v2_causal_av/omnidreams/argo_front_10fps_static_recon_teacher_exp3/checkpoints/iter_000010000}"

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
  1c_static)    NEED=(MV_CKPT_SV_STATIC) ;;
esac
for v in ${NEED[@]+"${NEED[@]}"}; do
  [ -n "${!v:-}" ] || { echo "$v is not set: stage $STAGE resumes from it" >&2; exit 1; }
done

# ---------------------------------- env --------------------------------------
WRAP="$POSTTRAIN/scripts/triton_per_rank_wrap.sh"

cd "$POSTTRAIN"
source ".venv/bin/activate"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-1800}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
# Inter-node transport. Values taken from scripts/train_e5.sh, which runs on this
# cluster: no InfiniBand, NCCL and Gloo both over eth0/IPv4, host NCCL plugins off.
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export NCCL_SOCKET_FAMILY="${NCCL_SOCKET_FAMILY:-AF_INET}"
export GLOO_SOCKET_FAMILY="${GLOO_SOCKET_FAMILY:-AF_INET}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export NCCL_NET_PLUGIN="${NCCL_NET_PLUGIN:-none}"
export NCCL_TUNER_PLUGIN="${NCCL_TUNER_PLUGIN:-none}"
# Surface collective hangs instead of sitting in them silently.
export TORCH_NCCL_DUMP_ON_TIMEOUT="${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}"
export TORCH_NCCL_ENABLE_MONITORING="${TORCH_NCCL_ENABLE_MONITORING:-1}"
export TORCH_NCCL_TRACE_BUFFER_SIZE="${TORCH_NCCL_TRACE_BUFFER_SIZE:-1048576}"
unset NCCL_BLOCKING_WAIT   # deprecated spelling; TORCH_NCCL_* above supersede it
export COSMOS_INTERNAL=0
export NVTE_FUSED_ATTN=0

# ------------------------------ rendezvous -----------------------------------
if [ -z "${MASTER_ADDR:-}" ] && [ -n "${OMPI_MCA_orte_hnp_uri:-}" ]; then
  MASTER_ADDR="${OMPI_MCA_orte_hnp_uri#*tcp://}"
  MASTER_ADDR="${MASTER_ADDR%%,*}"
  MASTER_ADDR="${MASTER_ADDR%:*}"
fi
if [ -z "${MASTER_ADDR:-}" ] && [ "$NNODES" -gt 1 ] && getent hosts mpimaster-0 >/dev/null 2>&1; then
  MASTER_ADDR="mpimaster-0"
fi
if [ -z "${MASTER_ADDR:-}" ]; then
  if [ "$NNODES" -eq 1 ]; then
    MASTER_ADDR="127.0.0.1"
  else
    echo "MASTER_ADDR is not set and could not be discovered. Set it to the rank-0 hostname/IP." >&2
    exit 2
  fi
fi
export MASTER_ADDR

if [ -n "${OMPI_COMM_WORLD_LOCAL_RANK:-}" ] && [ "${OMPI_COMM_WORLD_LOCAL_RANK}" != "0" ]; then
  echo "launch with one MPI process per node; got OMPI_COMM_WORLD_LOCAL_RANK=${OMPI_COMM_WORLD_LOCAL_RANK}" >&2
  exit 2
fi

WORLD=$((NNODES * NPROC))

echo "==> stage=$STAGE experiment=$EXP job.name=$JOB_NAME"
echo "==> nnodes=$NNODES node_rank=$NODE_RANK nproc_per_node=$NPROC world=$WORLD"
echo "==> master=$MASTER_ADDR:$MASTER_PORT"
echo "==> fsdp=${FSDP_SHARD:-<stage default>} cp=${CP:-<stage default>} res=${RES_H}x${RES_W} max_iter=$MAX_ITER"
echo "==> data_root=$DATA_ROOT"
if [ "$NODE_RANK" = "0" ]; then
  echo "==> launcher env: $(env | grep -E '^(OMPI_|PMI_|SLURM_|MASTER_|WORLD_SIZE|RANK|NODE_RANK)=' | sort | tr '\n' ' ')"
fi

if [ -n "$FSDP_SHARD" ] && [ $((WORLD % FSDP_SHARD)) -ne 0 ]; then
  echo "world=$WORLD is not divisible by FSDP_SHARD=$FSDP_SHARD" >&2; exit 1
fi
if [ -n "$CP" ] && [ $((WORLD % CP)) -ne 0 ]; then
  echo "world=$WORLD is not divisible by CP=$CP" >&2; exit 1
fi

# -------------------------------- launch -------------------------------------
[ -n "$FSDP_SHARD" ] && EXTRA_OVERRIDES+=("model.config.fsdp_shard_size=$FSDP_SHARD")
[ -n "$CP" ] && EXTRA_OVERRIDES+=("model_parallel.context_parallel_size=$CP")

TORCHRUN_ARGS=(--nproc_per_node="$NPROC" --master_port="$MASTER_PORT")
if [ "$NNODES" -gt 1 ]; then
  TORCHRUN_ARGS+=(--nnodes="$NNODES" --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR")
fi

python -m torch.distributed.run "${TORCHRUN_ARGS[@]}" \
  --no-python "$WRAP" python -m scripts.train \
  --config="$CONFIG" \
  -- experiment="$EXP" \
     "job.name=$JOB_NAME" \
     dataloader_train.data_root="$DATA_ROOT/train" \
     dataloader_val.data_root="$DATA_ROOT/val" \
     "dataloader_train.augmentation_config.resolution_hw=[${RES_H},${RES_W}]" \
     "dataloader_train.augmentation_config.fps_downsample_factor=$FPS_DS" \
     "dataloader_train.repeat_factor=$REPEAT" \
     "dataloader_val.augmentation_config.resolution_hw=[${RES_H},${RES_W}]" \
     "dataloader_val.augmentation_config.fps_downsample_factor=$FPS_DS" \
     "trainer.max_iter=$MAX_ITER" \
     "trainer.run_validation=$RUN_VALIDATION" \
     "trainer.run_validation_on_start=$RUN_VALIDATION" \
     "trainer.validation_iter=$VALIDATION_ITER" \
     "trainer.max_val_iter=$MAX_VAL_ITER" \
     "checkpoint.save_iter=$SAVE_ITER" \
     ${EXTRA_OVERRIDES[@]+"${EXTRA_OVERRIDES[@]}"}
