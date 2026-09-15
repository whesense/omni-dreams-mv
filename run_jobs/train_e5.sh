#!/usr/bin/env bash

if [ -z "${BASH_VERSION:-}" ]; then
  exec /bin/bash "$0" "$@"
fi

# set -euo pipefail

# Script for cluster launch where MPI starts one process per node.
# Each MPI rank then starts torchrun for all local GPUs on that node.
#
# AV2 static-recon bidirectional teacher launcher (EXPERIMENT=5 by default,
# teacher_cosmos2_2B_single_view_t24_hdmap_static_recon_vae). Bidirectional
# counterpart of train_e4_2.sh's E4: same static_recon + hdmap dual-hint
# fusion (post-training/omnidreams/experiments/causal/release.py:422-564),
# but full-block/non-causal (num_frame_per_block=state_t=24,
# split_cp_in_model=True) like E2, resumed from the L1b teacher checkpoint
# instead of L2a student-init. Expects DATA_ROOT_PATH/static_recon/<camera>/
# <uuid>.mp4 on disk (LocalMultiviewVideoDataset.static_recon_subdir
# default, unpatched) — same AV2 tree as E4. Trailing args are forwarded
# verbatim to scripts.train as Hydra overrides, same convention as
# samples/post-training/torchrun_smoke.sh.

OMNI_ROOT="${OMNI_ROOT:-/home/jovyan/users/shirokov/omni-dreams-mv}"
cd "${OMNI_ROOT}"

REL="${OMNI_RELEASE_DIR:-${OMNI_ROOT}/post-training}"
WRAP="${OMNI_ROOT}/samples/post-training/triton_per_rank_wrap.sh"

EXPERIMENT=5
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

DATA_ROOT_PATH="/home/jovyan/datasets/autonomous_vision/omnidreams_av2/train"
DATA_ROOT="dataloader_train.data_root=${DATA_ROOT_PATH}"
# dataloader_train and dataloader_val are independent Hydra config nodes —
# data_root defaults to the relative path "data" for both and is never
# hardcoded in release.py (by design, see CLAUDE.md), so it must be passed
# for dataloader_val explicitly too. Without this, launch() eagerly
# instantiates dataloader_val at startup (cosmos_oss/scripts/train.py) and
# LocalMultiviewVideoDataset.__init__ raises "No clips found under 'data'" —
# doubly true here since TEACHER_COSMOS2_2B_HDMAP_STATIC_RECON_VAE already
# defaults trainer.run_validation=True itself (release.py:523).
#
# Val is a real sibling split directory, not the internal 5% holdout —
# derived from DATA_ROOT_PATH so the two can't drift apart. val_holdout_frac
# defaults to 0.05 (LocalMultiviewVideoDataset), which would otherwise only
# use the last 5% of whatever's found under VAL_DATA_ROOT_PATH as val,
# silently dropping the rest — set it to 1.0 so the whole directory counts.
# Correspondingly, dataloader_train.val_holdout_frac=0.0 so train no longer
# reserves its own 5% now that val is external.
VAL_DATA_ROOT_PATH="${DATA_ROOT_PATH%/train}/val"
VAL_DATA_ROOT="dataloader_val.data_root=${VAL_DATA_ROOT_PATH}"
VAL_HOLDOUT_FRAC="dataloader_val.val_holdout_frac=1.0"
TRAIN_HOLDOUT_FRAC="dataloader_train.val_holdout_frac=0.0"
# The checkpoint path is built from job.name, NOT from the Hydra experiment name, so
# every run that changes what it is training needs its own name or it resumes into (and
# mixes checkpoints with) the previous one. See experiments/LOG.md for what each run was:
# `_v2` = exp1 (hint param group, x_embedder warm start, static dropout 0.1, from L1b);
# `_exp2` = exp1's recipe on the fixed hdmap data, initialised from exp1's weights.
# infer_e5.sh's JOB_DIR must track this, or inference silently reads the old run.
JOB_NAME="job.name=argo_front_10fps_static_recon_teacher_exp2"
# EXPERIMENT=5 init: model weights (only) from the latest checkpoint of INIT_JOB_NAME.
# Optimizer, scheduler and iteration start fresh — release.py sets load_training_state=False.
# A relaunch of JOB_NAME still resumes its own checkpoints: the DCP checkpointer prefers
# JOB_NAME's latest_checkpoint.txt over load_path (dcp.py keys_to_resume_during_load).
INIT_JOB_NAME="${INIT_JOB_NAME:-argo_front_10fps_static_recon_teacher_v2}"
INIT_CKPT_ROOT="${OMNI_CACHE_DIR}/imaginaire4-output/cosmos_v2_causal_av/omnidreams/${INIT_JOB_NAME}/checkpoints"
INIT_ITER="$({ tr -d '[:space:]' < "${INIT_CKPT_ROOT}/latest_checkpoint.txt"; } 2>/dev/null)"
if [[ "${EXPERIMENT}" == "5" && ( -z "${INIT_ITER}" || ! -d "${INIT_CKPT_ROOT}/${INIT_ITER}/model" ) ]]; then
  echo "ERROR: no usable init checkpoint under ${INIT_CKPT_ROOT} (latest_checkpoint.txt='${INIT_ITER}')" >&2
  exit 2
fi
# No trailing /model: the DCP checkpointer appends the key itself.
INIT_LOAD_PATH="checkpoint.load_path=${INIT_CKPT_ROOT}/${INIT_ITER}"
# exp2: half of exp1's 20 (release.py default). The branch is already trained, so it no
# longer needs the fast climb out of zero.
HINT_LR_MULT="optimizer.hint_lr_multiplier=${HINT_LR_MULT_VALUE:-10}"
# EXPERIMENT=4 is the causal student-init lineage, a different ancestry from the E5
# teacher above, so it needs its own name rather than sharing JOB_NAME. Same versioning
# rule applies to it: `_v2` because it now trains under the same recipe change as E5
# (hint param group + x_embedder warm start + static dropout 0.1 + text dropout 1.0),
# and reusing the bare `argo_front_10fps_static_recon` would resume into — and mix
# checkpoints with — the pre-change E4 run. Bump this whenever E4's recipe changes.
JOB_NAME_E4="job.name=argo_front_10fps_static_recon_v2"
# Matches the checkpoint's own pretraining/mid-training resolution
# (release.py COSMOS2_2B_DF_HDMAP_VAE_CHUNK2 / TEACHER_COSMOS2_2B_HDMAP_VAE,
# resolution_hw=(704, 1280)) rather than the release default for E4/E5
# ((1280, 976), chosen to match AV2's native rotated portrait aspect).
# LocalMultiviewVideoDataset resizes with plain torchvision.transforms.Resize
# (no aspect-preserving crop/pad), so this deliberately stretches AV2's
# native-portrait front-wide-camera frames into landscape — accepted
# trade-off to isolate whether resolution mismatch (vs. small-dataset
# fine-tuning itself) explains lower generation quality vs. the checkpoint.
# H and W must stay divisible by 16 (VAE /8 then patch size 2) — 704x1280
# already satisfies this, same as the release default did.
RESOLUTION="dataloader_train.augmentation_config.resolution_hw=[704,1280]"
# EXPERIMENT=5-only: release.py's E5 recipe (TEACHER_COSMOS2_2B_HDMAP_STATIC_RECON_VAE)
# hard-overrides dataloader_val.augmentation_config.resolution_hw to (1280,976)
# independently of dataloader_train (see release.py:553-560) — RESOLUTION
# above only touches dataloader_train, so without this, train and val would
# run at different resolutions once RESOLUTION is set to 704x1280.
VAL_RESOLUTION="dataloader_val.augmentation_config.resolution_hw=[704,1280]"
FPS_DOWNSAMPLE="dataloader_train.augmentation_config.fps_downsample_factor=1"
REPEAT="dataloader_train.repeat_factor=10"
# 30k, not 10k: the static-recon branch is zero-initialised and, even with its own
# faster param group (release.py optimizer.hint_lr_multiplier) and the x_embedder warm
# start (HintBranchWarmStart), it needs room to actually settle. The previous 10k run
# ended with the branch still growing, which is most of why its effect was faint.
MAX_ITER_VALUE=30000
# Checkpoints deliberately less often than validation: validation is cheap and its
# static-hint gain reading is the metric we watch, checkpoints are just disk.
SAVE_ITER_VALUE=2000
VALIDATION_ITER_VALUE=1000
MAX_ITER="trainer.max_iter=${MAX_ITER_VALUE}"
SAVE_ITER="checkpoint.save_iter=${SAVE_ITER_VALUE}"
# Cosine LR schedule (scheduler.f_max/f_min) is paced against cycle_lengths,
# which defaults to [400_000] in release.py — left at that default while
# max_iter is cut down to a few thousand, the LR never actually decays over
# the run. Keep this derived from MAX_ITER_VALUE so the two can't drift.
CYCLE_LENGTHS="scheduler.cycle_lengths=[${MAX_ITER_VALUE}]"
# EXPERIMENT=4/5-only: control_input_static_recon's CFG-style drop probability.
# 0.1, deliberately not 0.0. Dropping the hint 10% of the time costs a tenth of the
# sample budget and buys two things that 0.0 cannot:
#   * get_condition_uncondition forces a drop only for embedders with
#     dropout_rate > 1e-4. At 0.0 the CFG uncond branch keeps static_recon, so
#     `guidance` amplifies nothing about the hint. At 0.1 the hint is what the CFG
#     delta is made of — and since text is fully dropped (below) and hdmap never is,
#     it is the *only* thing in it. `guidance` becomes a clean "how hard to follow
#     static-recon" knob.
#   * the sweep's x0 panel becomes a *trained* static-free mode rather than an
#     out-of-distribution probe, so the rest of the row is read against something
#     meaningful.
# Set STATIC_DROPOUT=0.0 to go back to always-on (and then keep guidance at 1.0,
# or the second forward pass is pure waste).
STATIC_DROPOUT="${STATIC_DROPOUT:-0.1}"
DROPOUT_RATE="model.config.conditioner.control_input_static_recon.dropout_rate=${STATIC_DROPOUT}"
# EXPERIMENT=4/5: drop the text conditioning entirely for this iteration. AV2 captions
# are noisy, and at the release default (0.2) they compete for the same residual stream
# the hint writes into while also being the only thing `guidance` amplified. MVTextAttr
# with use_empty_string=False replaces a dropped caption with a zero embedding, which
# the model already saw in 20% of samples, so 1.0 is in-distribution rather than a new
# regime. Inference must then run with --no_negative_prompt: the negative-prompt path
# forces text back into *both* CFG branches, and this model has never seen non-zero
# text. Set TEXT_DROPOUT=0.2 to restore the release behaviour.
#
# This is a one-way door for the resulting checkpoint, not just for this run: after
# 30k iterations at 1.0 the model has no text conditioning left at all, so the
# checkpoint cannot feed anything downstream that expects a prompt — E3 self-forcing
# distillation, or the interactive/mp4 paths in the companion flashdreams repo —
# without training text back in first. It is a hint-conditioning research checkpoint.
TEXT_DROPOUT="${TEXT_DROPOUT:-1.0}"
TEXT_DROPOUT_RATE="model.config.conditioner.text.dropout_rate=${TEXT_DROPOUT}"
# hdmap stays at its release 0.0 (always on) — deliberately not touched.
# EXPERIMENT=5-only: trainer.run_validation already defaults to True for this
# experiment (release.py, unlike E4) — validation_iter still needs overriding
# (default is 100, far too frequent) so the val-loss reading and the sweep strip
# land at a useful cadence.
RUN_VALIDATION="trainer.run_validation=true"
RUN_VALIDATION_ON_START="trainer.run_validation_on_start=true"
VALIDATION_ITER="trainer.validation_iter=${VALIDATION_ITER_VALUE}"
MAX_VAL_ITER="trainer.max_val_iter=50"
# EXPERIMENT=4/5: labeled GT|hdmap|static-recon|generated strip once per validation
# round (PairedHintValViz callback, wired in release.py), with the generated panel
# repeated once per static-hint strength so "is there an effect at all" is readable
# at a glance instead of inferred from a with/without pair.
#   VIZ_IDX="0 5"  -> draw exactly those entries of the sorted-uuid val set
#                     (numbers from run_infer_e5.py's scenes.tsv `idx` column)
#   VIZ_N=2        -> else: first N of the val set
#   VIZ_SCENES=/abs/dir -> optional curated {video,hdmap,static_recon,caption}/
#                          <cam>/<uuid>.* dir (symlinks fine); idx/N apply to it
#   VIZ_ENABLED=false -> turn it off
#   VIZ_SWEEP="0 1 2 3" -> strengths to render; keep 0 and 1, they are the reference
#                          points the rest of the row is read against
#   VIZ_SWEEP_AXIS=guidance -> sweep the CFG scale instead of the input-side hint
#                          scale. Do not sweep both: they are different levers
#                          (input injection vs. output extrapolation) and varying
#                          them together makes the row unreadable.
#   VIZ_SHOW_PROMPT=true -> draw the scene's ai_caption in the caption bar. Off by
#                          default: TEXT_DROPOUT=1.0 above means the caption never
#                          reaches the forward pass. The prompt is still in the log line.
VIZ_ENABLED="${VIZ_ENABLED:-true}"
VIZ_N="${VIZ_N:-1}"
VIZ_IDX="${VIZ_IDX:-1}"   # selected scene: val-set index 1 (from scenes.tsv)
VIZ_SCENES="${VIZ_SCENES:-}"
VIZ_SWEEP="${VIZ_SWEEP:-0 1 2 3}"
VIZ_SWEEP_AXIS="${VIZ_SWEEP_AXIS:-static_scale}"
VIZ_SHOW_PROMPT="${VIZ_SHOW_PROMPT:-false}"
VIZ_ARGS=("trainer.callbacks.paired_hint_val_viz.enabled=${VIZ_ENABLED}")
VIZ_ARGS+=("trainer.callbacks.paired_hint_val_viz.show_prompt=${VIZ_SHOW_PROMPT}")
if [[ -n "${VIZ_IDX}" ]]; then
  VIZ_ARGS+=("trainer.callbacks.paired_hint_val_viz.scene_indices=[$(echo "${VIZ_IDX}" | tr ' ' ',')]")
else
  VIZ_ARGS+=("trainer.callbacks.paired_hint_val_viz.num_samples=${VIZ_N}")
fi
VIZ_ARGS+=("trainer.callbacks.paired_hint_val_viz.sweep_axis=${VIZ_SWEEP_AXIS}")
VIZ_ARGS+=("trainer.callbacks.paired_hint_val_viz.sweep_values=[$(echo "${VIZ_SWEEP}" | tr ' ' ',')]")
[[ -n "${VIZ_SCENES}" ]] && VIZ_ARGS+=("trainer.callbacks.paired_hint_val_viz.scenes_data_root=${VIZ_SCENES}")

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
  4)
    # Static-recon counterpart of E1: same L2a student-init lineage, plus a
    # second additive control_input_static_recon hint branch fused into the
    # DiT alongside hdmap (post-training/omnidreams/experiments/causal/release.py:273-393).
    # Expects DATA_ROOT_PATH/static_recon/<camera>/<uuid>.mp4 on disk
    # (LocalMultiviewVideoDataset.static_recon_subdir default, unpatched).
    # Own job.name (JOB_NAME_E4, versioned like JOB_NAME) so checkpoints don't collide
    # with your E1 runs or with an earlier, differently-configured E4 run.
    python -m torch.distributed.run "${TORCHRUN_ARGS[@]}" \
      --no-python "${WRAP}" python -m scripts.train \
      --config=omnidreams/_src/omnidreams/configs/causal_cosmos2/config.py \
      -- experiment=causal_cosmos2_2B_single_view_chunk2_t24_hdmap_static_recon_vae \
      "${JOB_NAME_E4}" \
      model.config.fsdp_shard_size=8 \
      model_parallel.context_parallel_size=8 \
      "${DROPOUT_RATE}" "${TEXT_DROPOUT_RATE}" \
      "${VIZ_ARGS[@]}" \
      "${RUN_VALIDATION}" "${RUN_VALIDATION_ON_START}" "${VALIDATION_ITER}" "${MAX_VAL_ITER}" \
      "${DATA_ROOT}" "${VAL_DATA_ROOT}" "${VAL_HOLDOUT_FRAC}" "${TRAIN_HOLDOUT_FRAC}" "${RESOLUTION}" "${VAL_RESOLUTION}" "${FPS_DOWNSAMPLE}" "${REPEAT}" "${MAX_ITER}" "${SAVE_ITER}" "${CYCLE_LENGTHS}" "$@"
    ;;
  5)
    # Static-recon counterpart of E2: same L1b teacher lineage
    # (TEACHER_COSMOS2_2B_HDMAP_STATIC_RECON_VAE), bidirectional/full-block
    # (num_frame_per_block=state_t=24, split_cp_in_model=True) rather than
    # causal-chunked, plus the same second additive control_input_static_recon
    # hint branch as E4 fused into the DiT alongside hdmap
    # (post-training/omnidreams/experiments/causal/release.py:422-564).
    # fsdp_shard_size/context_parallel_size=8 and run_validation=True are
    # already the class's own defaults; passed explicitly here for parity
    # with the other cases. Expects the same DATA_ROOT_PATH/static_recon/
    # <camera>/<uuid>.mp4 tree as E4. Own job.name so checkpoints don't
    # collide with E2 or E4 runs.
    python -m torch.distributed.run "${TORCHRUN_ARGS[@]}" \
      --no-python "${WRAP}" python -m scripts.train \
      --config=omnidreams/_src/omnidreams/configs/causal_cosmos2/config.py \
      -- experiment=teacher_cosmos2_2B_single_view_t24_hdmap_static_recon_vae \
      "${JOB_NAME}" \
      "${INIT_LOAD_PATH}" "${HINT_LR_MULT}" \
      model.config.fsdp_shard_size=8 \
      model_parallel.context_parallel_size=8 \
      "${DROPOUT_RATE}" "${TEXT_DROPOUT_RATE}" \
      "${VIZ_ARGS[@]}" \
      "${RUN_VALIDATION}" "${RUN_VALIDATION_ON_START}" "${VALIDATION_ITER}" "${MAX_VAL_ITER}" \
      "${DATA_ROOT}" "${VAL_DATA_ROOT}" "${VAL_HOLDOUT_FRAC}" "${TRAIN_HOLDOUT_FRAC}" "${RESOLUTION}" "${VAL_RESOLUTION}" "${FPS_DOWNSAMPLE}" "${REPEAT}" "${MAX_ITER}" "${SAVE_ITER}" "${CYCLE_LENGTHS}" "$@"
    ;;
  *)
    echo "ERROR: EXPERIMENT must be 1, 2, 3, 4, or 5; got ${EXPERIMENT}" >&2
    exit 2
    ;;
esac
