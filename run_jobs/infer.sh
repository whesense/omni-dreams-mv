#!/usr/bin/env bash

if [ -z "${BASH_VERSION:-}" ]; then
  exec /bin/bash "$0" "$@"
fi

# Single-view causal inference for the argo_front_10fps fine-tune.
# Uses the Hydra experiment config from training (E1), not job.name.

OMNI_ROOT="${OMNI_ROOT:-/opt/omni-dreams}"
RUN_JOBS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${OMNI_ROOT}"

# Match train.sh: do not inherit cluster defaults like $HOME/.cache/omni-dreams.
export OMNI_CACHE_DIR="/home/jovyan/users/shirokov/omni-dreams-cache"
export HF_HOME="${OMNI_CACHE_DIR}/huggingface"
export TMPDIR="${OMNI_CACHE_DIR}/tmp"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"

mkdir -p "${OMNI_CACHE_DIR}" "${HF_HOME}" "${TMPDIR}"

if command -v nvidia-smi >/dev/null 2>&1; then
  NUM_GPUS="$(nvidia-smi -L 2>/dev/null | awk '/^GPU [0-9]+:/{count++} END{print count+0}')"
else
  NUM_GPUS=0
fi

if [[ "${NUM_GPUS}" -le 0 ]]; then
  echo "ERROR: could not detect GPUs via nvidia-smi" >&2
  exit 1
fi

TORCHRUN_NPROC="${TORCHRUN_NPROC:-${NPROC:-${NUM_GPUS}}}"
TORCHRUN_PORT="${TORCHRUN_PORT:-${MASTER_PORT:-12349}}"

if (( TORCHRUN_NPROC < 8 )); then
  echo "ERROR: inference requires at least 8 GPUs for this config; detected TORCHRUN_NPROC=${TORCHRUN_NPROC}" >&2
  exit 2
fi

# shellcheck disable
source samples/post-training/_env.sh

REL="${OMNI_RELEASE_DIR:-${OMNI_ROOT}/post-training}"
source "${REL}/.venv/bin/activate"
cd "${REL}"

export PYTHONPATH="${REL}/packages/cosmos-cuda:${REL}/packages/cosmos-oss:${REL}${PYTHONPATH:+:${PYTHONPATH}}"

# Hydra experiment config (NOT job.name).
HYDRA_EXPERIMENT="${HYDRA_EXPERIMENT:-causal_cosmos2_2B_single_view_chunk2_t24_hdmap_vae}"
JOB_DIR="/home/jovyan/users/shirokov/omni-dreams-cache/imaginaire4-output/cosmos_v2_causal_av/omnidreams/argo_front_10fps"
DATA_ROOT="${DATA_ROOT:-/home/jovyan/datasets/autonomous_vision/omnidreams/val}"
SAVE_ROOT="${SAVE_ROOT:-${JOB_DIR}/infer_val}"

CKPT_ROOT="${JOB_DIR}/checkpoints"
CKPT_PATH="${CKPT_PATH:-}"
if [[ -z "${CKPT_PATH}" ]]; then
  if [[ -n "${CKPT_ITER:-}" ]]; then
    CKPT_PATH="${CKPT_ROOT}/iter_$(printf '%08d' "${CKPT_ITER}")/model"
  elif [[ -s "${CKPT_ROOT}/latest_checkpoint.txt" ]]; then
    latest_iter="$(tr -d '[:space:]' < "${CKPT_ROOT}/latest_checkpoint.txt")"
    if [[ -z "${latest_iter}" ]]; then
      echo "ERROR: ${CKPT_ROOT}/latest_checkpoint.txt is empty" >&2
      exit 2
    fi
    CKPT_PATH="${CKPT_ROOT}/${latest_iter}/model"
  else
    latest_iter="$(ls -1d "${CKPT_ROOT}"/iter_* 2>/dev/null | sort | tail -1)"
    latest_iter="${latest_iter##*/}"
    if [[ -z "${latest_iter}" ]]; then
      echo "ERROR: no checkpoints found under ${CKPT_ROOT}" >&2
      exit 2
    fi
    CKPT_PATH="${CKPT_ROOT}/${latest_iter}/model"
  fi
fi

if [[ ! -e "${CKPT_PATH}" ]]; then
  echo "ERROR: checkpoint not found at ${CKPT_PATH}" >&2
  echo "Set CKPT_PATH or CKPT_ITER. Available checkpoints:" >&2
  ls -1 "${CKPT_ROOT}" 2>/dev/null || true
  exit 2
fi

mkdir -p "${SAVE_ROOT}"

echo "[$(hostname)] inference: hydra_experiment=${HYDRA_EXPERIMENT}, job_dir=${JOB_DIR}"
echo "[$(hostname)] checkpoint=${CKPT_PATH}"
echo "[$(hostname)] data_root=${DATA_ROOT}"
echo "[$(hostname)] save_root=${SAVE_ROOT}"

python -m torch.distributed.run \
  --nproc_per_node="${TORCHRUN_NPROC}" \
  --master_port="${TORCHRUN_PORT}" \
  "${RUN_JOBS_DIR}/infer_i2v.py" \
  --experiment "${HYDRA_EXPERIMENT}" \
  --ckpt_path "${CKPT_PATH}" \
  --context_parallel_size "${TORCHRUN_NPROC}" \
  --input_is_train_data \
  --max_samples "${MAX_SAMPLES:-1}" \
  --num_conditional_frames "${NUM_CONDITIONAL_FRAMES:-1}" \
  --guidance "${GUIDANCE:-3}" \
  --fps "${FPS:-10}" \
  --save_root "${SAVE_ROOT}" \
  --save_output_for_viz \
  -- \
  dataloader_train.data_root="${DATA_ROOT}" \
  dataloader_train.augmentation_config.resolution_hw=[1280,976] \
  dataloader_train.augmentation_config.fps_downsample_factor=1 \
  model_parallel.context_parallel_size="${TORCHRUN_NPROC}" \
  "$@"
