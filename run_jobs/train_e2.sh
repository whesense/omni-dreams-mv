#!/usr/bin/env bash

if [ -z "${BASH_VERSION:-}" ]; then
  exec /bin/bash "$0" "$@"
fi

# set -euo pipefail

# Script for cluster launch where MPI starts one process per node.
# Each MPI rank then starts torchrun for all local GPUs on that node.
#
# Bidirectional mid-train teacher launcher (EXPERIMENT=2 by default, L1b,
# teacher_cosmos2_2B_single_view_t24_hdmap_vae). Same PAI-NuRec dataset and
# resolution as train.sh's E1/E2/E3 defaults — this is a mid-training run,
# not a fine-tune, so it deliberately does not pull in the AV2/static-recon
# dataset overrides from train_e4_2.sh. HD-map conditioning is wired in by
# the vendored experiment config itself (control_input_hdmap_bbox, always-on,
# dropout_rate=0.0 — see hdmap_cond.md) and needs no extra flags here.
# Trailing args are forwarded verbatim to scripts.train as Hydra overrides,
# same convention as samples/post-training/torchrun_smoke.sh.

OMNI_ROOT="${OMNI_ROOT:-/home/jovyan/users/shirokov/omni-dreams-mv}"
cd "${OMNI_ROOT}"

REL="${OMNI_RELEASE_DIR:-${OMNI_ROOT}/post-training}"
WRAP="${OMNI_ROOT}/samples/post-training/triton_per_rank_wrap.sh"

EXPERIMENT=2
if command -v nvidia-smi >/dev/null 2>&1; then
  NUM_GPUS="$(nvidia-smi -L 2>/dev/null | awk '/^GPU [0-9]+:/{count++} END{print count+0}')"
else
  NUM_GPUS=0
fi

if [[ "${NUM_GPUS}" -le 0 ]]; then
  echo "ERROR: could not detect GPUs via nvidia-smi" >&2
  exit 1
fi

WORLD_SIZE="${WORLD_SIZE:-${OMPI_COMM_WORLD_SIZE:-1}}"
NNODES="${NNODES:-${WORLD_SIZE}}"
NODE_RANK="${NODE_RANK:-${OMPI_COMM_WORLD_RANK:-0}}"
MASTER_ADDR="${MASTER_ADDR:-}"
TORCHRUN_PORT="${TORCHRUN_PORT:-${MASTER_PORT:-12347}}"
TORCHRUN_NPROC="${TORCHRUN_NPROC:-${NPROC:-${NUM_GPUS}}}"
TOTAL_GPUS="$((TORCHRUN_NPROC * WORLD_SIZE))"
# Omni-Dreams helper scripts also look at NPROC/MASTER_PORT.
NPROC="${NPROC:-${TORCHRUN_NPROC}}"
MASTER_PORT="${MASTER_PORT:-${TORCHRUN_PORT}}"

export OMNI_CACHE_DIR="/home/jovyan/users/shirokov/omni-dreams-cache"
export HF_HOME="${OMNI_CACHE_DIR}/huggingface"
export TMPDIR="${OMNI_CACHE_DIR}/tmp"
# Must be set before any `uv sync` — uv builds flash-attn here; the default
# ($HOME/.cache/uv) can be too small/slow. Reused across checkouts, so a
# fresh clone's `uv sync` mostly hits cache instead of rebuilding.
export UV_CACHE_DIR="${OMNI_CACHE_DIR}/uv"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"

mkdir -p "${OMNI_CACHE_DIR}" "${HF_HOME}" "${TMPDIR}" "${UV_CACHE_DIR}"

if [[ ! -s "${HF_HOME}/token" && -n "${HF_TOKEN:-}" ]]; then
  printf '%s' "${HF_TOKEN}" > "${HF_HOME}/token"
  chmod 600 "${HF_HOME}/token"
fi

if (( TORCHRUN_NPROC < 8 )); then
  echo "ERROR: Omni-Dreams post-training requires at least 8 GPUs per launch; detected TORCHRUN_NPROC=${TORCHRUN_NPROC}" >&2
  exit 2
fi

if [[ -n "${OMPI_COMM_WORLD_LOCAL_RANK:-}" && "${OMPI_COMM_WORLD_LOCAL_RANK}" != "0" ]]; then
  echo "ERROR: this script must be launched with one MPI process per node. Got OMPI_COMM_WORLD_LOCAL_RANK=${OMPI_COMM_WORLD_LOCAL_RANK}" >&2
  exit 2
fi

if [[ -z "${MASTER_ADDR}" && -n "${OMPI_MCA_orte_hnp_uri:-}" ]]; then
  MASTER_ADDR="${OMPI_MCA_orte_hnp_uri#*tcp://}"
  MASTER_ADDR="${MASTER_ADDR%%,*}"
  MASTER_ADDR="${MASTER_ADDR%:*}"
fi

if [[ -z "${MASTER_ADDR}" && "${NNODES}" -gt 1 ]] && getent hosts mpimaster-0 >/dev/null 2>&1; then
  MASTER_ADDR="mpimaster-0"
fi

if [[ -z "${MASTER_ADDR}" ]]; then
  if (( NNODES == 1 )); then
    MASTER_ADDR="127.0.0.1"
  else
    echo "ERROR: MASTER_ADDR is not set and could not be discovered. Set MASTER_ADDR to rank-0 node hostname/IP." >&2
    exit 2
  fi
fi

export WORLD_SIZE NNODES NODE_RANK MASTER_ADDR MASTER_PORT TORCHRUN_PORT TORCHRUN_NPROC TOTAL_GPUS NPROC

OMNI_RUN_ID="${OMNI_RUN_ID:-${OMPI_COMM_WORLD_JOBID:-${OMPI_MCA_orte_ess_jobid:-}}}"
if [[ -z "${OMNI_RUN_ID}" ]]; then
  OMNI_RUN_ID="${MASTER_PORT}_${NNODES}"
  echo "WARN: OMNI_RUN_ID is not set and MPI job id was not found; using ${OMNI_RUN_ID}. Set OMNI_RUN_ID to a unique value per cluster run if reusing MASTER_PORT." >&2
fi
SETUP_STARTED_MARKER="${OMNI_CACHE_DIR}/.setup_env_${OMNI_RUN_ID}_started"
SETUP_DONE_MARKER="${OMNI_CACHE_DIR}/.setup_env_${OMNI_RUN_ID}_done"

# Conservative cluster defaults. Override from the job environment if needed.
export GLOO_SOCKET_FAMILY="${GLOO_SOCKET_FAMILY:-AF_INET}"
export NCCL_SOCKET_FAMILY="${NCCL_SOCKET_FAMILY:-AF_INET}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-}"
export TORCH_DISTRIBUTED_DEBUG="${TORCH_DISTRIBUTED_DEBUG:-OFF}"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-1800}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_DUMP_ON_TIMEOUT="${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}"
export TORCH_NCCL_ENABLE_MONITORING="${TORCH_NCCL_ENABLE_MONITORING:-1}"
export TORCH_NCCL_TRACE_BUFFER_SIZE="${TORCH_NCCL_TRACE_BUFFER_SIZE:-1048576}"
export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
unset NCCL_BLOCKING_WAIT

# Disable fragile host NCCL plugins only when requested. Set OMNI_DISABLE_NCCL_PLUGINS=0 to keep them.
if [[ "${OMNI_DISABLE_NCCL_PLUGINS:-1}" == "1" ]]; then
  export NCCL_NET_PLUGIN="${NCCL_NET_PLUGIN:-none}"
  export NCCL_TUNER_PLUGIN="${NCCL_TUNER_PLUGIN:-none}"
fi

if [[ ! -s "${HF_HOME}/token" ]]; then
  echo "ERROR: Hugging Face token file not found at ${HF_HOME}/token" >&2
  echo "Create it before launch or mount a shared OMNI_CACHE_DIR containing huggingface/token." >&2
  exit 2
fi

echo "[$(hostname)] Detected NUM_GPUS=${NUM_GPUS}, WORLD_SIZE=${WORLD_SIZE}, TOTAL_GPUS=${TOTAL_GPUS}, nproc_per_node=${TORCHRUN_NPROC}, node_rank=${NODE_RANK}, master_addr=${MASTER_ADDR:-<unset>}, port=${TORCHRUN_PORT}, cache=${OMNI_CACHE_DIR}, root=${OMNI_ROOT}"

# Rank 0 performs online staging first. The script is idempotent and stores large assets in OMNI_CACHE_DIR.
if [[ "${NODE_RANK}" == "0" ]]; then
  # setup_env.sh hard-fails at its dataset-staging step if the venv isn't
  # built yet ("$REL/.venv/bin/python missing. Run 'uv sync ...' first.") —
  # true on a fresh checkout (e.g. this NFS clone) even if some other
  # checkout (e.g. an image-baked /opt copy) already has one. Build it here
  # first; idempotent, skipped once .venv exists.
  if [[ ! -x "${REL}/.venv/bin/python" ]]; then
    echo "[$(hostname)] rank 0: no venv at ${REL}/.venv, running uv sync --extra=cu128"
    command -v uv >/dev/null 2>&1 || {
      echo "ERROR: uv not found on PATH. Install: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
      exit 1
    }
    (cd "${REL}" && uv sync --extra=cu128)
  fi
  echo "[$(hostname)] rank 0: running setup_env.sh with downloads enabled"
  rm -f "${SETUP_STARTED_MARKER}" "${SETUP_DONE_MARKER}"
  touch "${SETUP_STARTED_MARKER}"
  bash samples/post-training/setup_env.sh
  touch "${SETUP_DONE_MARKER}"
fi

# Poor man's MPI barrier via shared cache marker. Keep this on a shared filesystem.
if (( NNODES > 1 )); then
  echo "[$(hostname)] waiting for rank 0 setup marker"
  for _ in $(seq 1 "${OMNI_SETUP_WAIT_SECONDS:-7200}"); do
    [[ -f "${SETUP_DONE_MARKER}" ]] && break
    sleep 1
  done
  if [[ ! -f "${SETUP_DONE_MARKER}" ]]; then
    echo "ERROR: timed out waiting for ${SETUP_DONE_MARKER}" >&2
    exit 2
  fi
fi

# Run again on every node to create local symlinks and patch local venv paths.
echo "[$(hostname)] rank ${NODE_RANK}: running local setup_env.sh finalization"
bash samples/post-training/setup_env.sh

# shellcheck disable=SC1091
source samples/post-training/_env.sh

source "${REL}/.venv/bin/activate"
cd "${REL}"

export PYTHONPATH="${REL}/packages/cosmos-cuda:${REL}/packages/cosmos-oss:${REL}${PYTHONPATH:+:${PYTHONPATH}}"

TORCHRUN_ARGS=(
  --nproc_per_node="${TORCHRUN_NPROC}"
  --master_port="${TORCHRUN_PORT}"
)

if (( NNODES > 1 )); then
  TORCHRUN_ARGS+=(
    --nnodes="${NNODES}"
    --node_rank="${NODE_RANK}"
    --master_addr="${MASTER_ADDR}"
  )
fi

DATA_ROOT="dataloader_train.data_root=/home/jovyan/datasets/autonomous_vision/omnidreams/train"
JOB_NAME="job.name=argo_front_10fps"
# Portrait 1550x2048; H and W must be divisible by 16 (VAE /8 then patch size 2).
RESOLUTION="dataloader_train.augmentation_config.resolution_hw=[1280,976]"
FPS_DOWNSAMPLE="dataloader_train.augmentation_config.fps_downsample_factor=1"
REPEAT="dataloader_train.repeat_factor=10"
MAX_ITER_VALUE=10000
SAVE_ITER_VALUE=1000
MAX_ITER="trainer.max_iter=${MAX_ITER_VALUE}"
SAVE_ITER="checkpoint.save_iter=${SAVE_ITER_VALUE}"
# Cosine LR schedule (scheduler.f_max/f_min) is paced against cycle_lengths,
# which defaults to [400_000] in release.py — left at that default while
# max_iter is cut down to a few thousand, the LR never actually decays over
# the run. Keep this derived from MAX_ITER_VALUE so the two can't drift.
CYCLE_LENGTHS="scheduler.cycle_lengths=[${MAX_ITER_VALUE}]"

echo "[$(hostname)] starting torchrun: experiment=${EXPERIMENT}, args=${TORCHRUN_ARGS[*]}"

case "${EXPERIMENT}" in
  1)
    python -m torch.distributed.run "${TORCHRUN_ARGS[@]}" \
      --no-python "${WRAP}" python -m scripts.train \
      --config=omnidreams/_src/omnidreams/configs/causal_cosmos2/config.py \
      -- experiment=causal_cosmos2_2B_single_view_chunk2_t24_hdmap_vae \
      "${JOB_NAME}" \
      model.config.fsdp_shard_size=8 \
      model_parallel.context_parallel_size=8 \
      "${DATA_ROOT}" "${RESOLUTION}" "${FPS_DOWNSAMPLE}" "${REPEAT}" "${MAX_ITER}" "${SAVE_ITER}" "${CYCLE_LENGTHS}" "$@"
    ;;
  2)
    # Bidirectional teacher mid-train (L1b). Same hdmap-conditioned dataset
    # and net.additional_patch_embedding fusion as E1/E3 (see hdmap_cond.md);
    # split_cp_in_model=True and num_frame_per_block=state_t (full-block, not
    # causal-chunked) are set by the release experiment config itself, not
    # here — only the parallelism *degrees* are passed on the CLI.
    python -m torch.distributed.run "${TORCHRUN_ARGS[@]}" \
      --no-python "${WRAP}" python -m scripts.train \
      --config=omnidreams/_src/omnidreams/configs/causal_cosmos2/config.py \
      -- experiment=teacher_cosmos2_2B_single_view_t24_hdmap_vae \
      "${JOB_NAME}" \
      model.config.fsdp_shard_size=8 \
      model_parallel.context_parallel_size=8 \
      "${DATA_ROOT}" "${RESOLUTION}" "${FPS_DOWNSAMPLE}" "${REPEAT}" "${MAX_ITER}" "${SAVE_ITER}" "${CYCLE_LENGTHS}" "$@"
    ;;
  3)
    python -m torch.distributed.run "${TORCHRUN_ARGS[@]}" \
      --no-python "${WRAP}" python -m scripts.train \
      --config=omnidreams/_src/omnidreams/configs/self_forcing/config.py \
      -- experiment=cosmos_v2_2b_SF_res720p_fps30_i2v_hdmap_chunk2_vae_encode_loc6_release \
      "${JOB_NAME}" \
      job.wandb_mode=disabled \
      "${DATA_ROOT}" "${RESOLUTION}" "${FPS_DOWNSAMPLE}" "${REPEAT}" "${MAX_ITER}" "${SAVE_ITER}" "${CYCLE_LENGTHS}" "$@"
    ;;
  *)
    echo "ERROR: EXPERIMENT must be 1, 2, or 3; got ${EXPERIMENT}" >&2
    exit 2
    ;;
esac
