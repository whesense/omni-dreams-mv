#!/usr/bin/env bash

if [ -z "${BASH_VERSION:-}" ]; then
  exec /bin/bash "$0" "$@"
fi

# Bidirectional static-recon teacher (E5) rendering job — counterpart of
# infer.sh but for train_e5.sh's checkpoint (L1b teacher lineage,
# teacher_cosmos2_2B_single_view_t24_hdmap_static_recon_vae, full-block /
# non-causal, hdmap + static_recon dual-hint fusion). Uses the Hydra
# experiment config from training (E5), not job.name — job.name is only used
# below to locate the checkpoint dir that train_e5.sh wrote to.
#
# Unlike infer.sh (E1), OMNI_ROOT defaults to the NFS checkout, not the
# baked /opt/omni-dreams image: the static-recon (E4/E5) experiment defs in
# post-training/omnidreams/experiments/causal/release.py may postdate the
# last image bake, and Hydra's ConfigStore only has whatever
# omnidreams.experiments resolves to on PYTHONPATH at import time. train_e5.sh
# reads from this same NFS path, so this is guaranteed to have the checkpoint
# it wrote matched by an experiment registration that actually knows it.
OMNI_ROOT="${OMNI_ROOT:-/home/jovyan/users/shirokov/omni-dreams-mv}"
RUN_JOBS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${OMNI_ROOT}"

# Match train_e5.sh: do not inherit cluster defaults like $HOME/.cache/omni-dreams.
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

# Unlike training (which needs context_parallel_size=8 to fit E5's memory
# footprint across a large batch), single-clip inference of a T=24-latent-frame
# block fits comfortably on one GPU. Default to a single-process, CP=1 launch
# — the min-8-GPU floor from training (CLAUDE.md/SKILL.md) doesn't apply to
# inference, and multi-rank CP=1 would additionally race: infer_i2v.py's main()
# only guards video-file writes behind `if context_parallel_size > 1: rank0 =
# (rank==0)`, so with CP=1 every rank thinks it's rank0 and all would write the
# same output file concurrently. Override TORCHRUN_NPROC to run on more GPUs,
# but keep NPROC/CP equal to avoid that race unless you know the batching story.
TORCHRUN_NPROC="${TORCHRUN_NPROC:-${NPROC:-1}}"
TORCHRUN_PORT="${TORCHRUN_PORT:-${MASTER_PORT:-12349}}"
RENDER_CP="${RENDER_CP:-${TORCHRUN_NPROC}}"

# shellcheck disable
source samples/post-training/_env.sh

REL="${OMNI_RELEASE_DIR:-${OMNI_ROOT}/post-training}"
source "${REL}/.venv/bin/activate"
cd "${REL}"

export PYTHONPATH="${REL}/packages/cosmos-cuda:${REL}/packages/cosmos-oss:${REL}${PYTHONPATH:+:${PYTHONPATH}}"

# Hydra experiment config (NOT job.name).
HYDRA_EXPERIMENT="${HYDRA_EXPERIMENT:-teacher_cosmos2_2B_single_view_t24_hdmap_static_recon_vae}"
# job.path_local = IMAGINAIRE_OUTPUT_ROOT/<project>/<group>/<name>. project
# ("cosmos_v2_causal_av") comes from causal_cosmos2/config.py, group
# ("omnidreams") from release.py's TEACHER_COSMOS2_2B_HDMAP_STATIC_RECON_VAE
# — name is train_e5.sh's JOB_NAME override on the cluster, NOT the experiment's
# own default job.name, so this must track that script whenever it changes.
# Getting it wrong is silent: inference just reads an older run's checkpoints.
# Set JOB_NAME=<name> to point at a previous run (see experiments/LOG.md):
#   argo_front_10fps_static_recon_teacher, fixed_argo_front_10fps_static_recon_teacher
#   argo_front_10fps_static_recon_teacher_v2    <- exp1 (hdmap data desynced)
#   argo_front_10fps_static_recon_teacher_exp2  <- exp2 (fixed hdmap, init from exp1)
JOB_NAME="${JOB_NAME:-argo_front_10fps_static_recon_teacher_exp2}"
JOB_DIR="${OMNI_CACHE_DIR}/imaginaire4-output/cosmos_v2_causal_av/omnidreams/${JOB_NAME}"
# Sibling "val" of train_e5.sh's static-recon AV2 DATA_ROOT_PATH. Must contain
# the same DATA_ROOT/static_recon/<camera>/<uuid>.mp4 tree as train — the
# release experiment config wires camera_static_recon_key_mapping into
# dataloader_train itself (release.py:528-543), so pointing data_root here is
# enough; no extra override is needed to pick up the static_recon hint.
DATA_ROOT="${DATA_ROOT:-/home/jovyan/datasets/autonomous_vision/omnidreams_av2/val}"
# SAVE_SUBDIR lets a wrapper (infer_e5_scale.sh) put its output in a sibling
# directory without having to restate JOB_DIR.
SAVE_ROOT="${SAVE_ROOT:-${JOB_DIR}/${SAVE_SUBDIR:-infer_val}}"

CKPT_ROOT="${JOB_DIR}/checkpoints"
CKPT_PATH="${CKPT_PATH:-}"
# Defaults to the NEWEST checkpoint, not a pinned iteration. checkpoints/ survives
# across relaunches of the same job.name, so a pin (this used to default to 10000)
# silently renders a previous run's checkpoint once training is restarted — the
# failure mode is a plausible-looking video of the wrong model, which is worse than
# an error. Set CKPT_ITER=4000 to pin deliberately, or CKPT_PATH for a full path.
#
# Defaults are set here rather than passed in from run_infer_e5.py because mpirun's
# job launcher does not run `script` through a shell: it tokenizes the string and
# treats the first token as the executable, so a `VAR=value bash ...` shell-style
# prefix from the Python side breaks with "mpirun was unable to find the specified
# executable file" (it tries to exec "VAR=value" itself). Env vars for this script
# must be real environment variables set before invocation, or defaulted in here —
# never passed as a leading `KEY=VAL` token in the job's script string.
CKPT_ITER="${CKPT_ITER-}"
if [[ -z "${CKPT_PATH}" ]]; then
  if [[ -n "${CKPT_ITER:-}" ]]; then
    CKPT_PATH="${CKPT_ROOT}/iter_$(printf '%09d' "${CKPT_ITER}")/model"
  # latest_checkpoint.txt is the safe pointer while training is still running:
  # DistributedCheckpointer writes it only after every dcp.save() for that iteration
  # has returned (predict2/checkpointer/dcp.py:666-677), so it never names a
  # half-written iter_* directory. The ls fallback below has no such guarantee and
  # only runs if the file is missing entirely.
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

# Defaults to scanning the first 20 val scenes (sample_index 0..19), each rendered twice
# (with/without control_input_static_recon, same seed) and saved as one gt+with+without
# stacked video per sample, instead of the normal single-sample infer_sample_* output.
# Set COMPARE_STATIC_RECON=0 to go back to the plain single-sample render; override
# SAMPLE_INDEX/NUM_COMPARE_SAMPLES to scan a different range. These must land before the
# `--` below — infer_i2v.py's own argparse, not Hydra.
SAMPLE_INDEX="${SAMPLE_INDEX:-0}"
NUM_COMPARE_SAMPLES="${NUM_COMPARE_SAMPLES:-20}"
# SAMPLE_INDICES="0 5" -> render exactly those dataloader indices (overrides
# SAMPLE_INDEX / NUM_COMPARE_SAMPLES). Use once you've picked from scenes.tsv.
SAMPLE_INDICES="${SAMPLE_INDICES:-}"
COMPARE_STATIC_RECON="${COMPARE_STATIC_RECON:-1}"
# Per-panel width in the labeled 5-column strip (GT | HD-map | static-recon |
# gen w/ static | gen hdmap-only). 512 keeps the row well under the H.264 max
# frame width; raise for more detail if your ffmpeg build allows wider frames.
PANEL_WIDTH="${PANEL_WIDTH:-512}"
COMPARE_ARGS=(--panel_width "${PANEL_WIDTH}")
if [[ -n "${SAMPLE_INDICES}" ]]; then
  # shellcheck disable=SC2206
  COMPARE_ARGS+=(--sample_indices ${SAMPLE_INDICES})
else
  COMPARE_ARGS+=(--sample_index "${SAMPLE_INDEX}" --num_compare_samples "${NUM_COMPARE_SAMPLES}")
fi
if [[ "${COMPARE_STATIC_RECON}" == "1" ]]; then
  COMPARE_ARGS+=(--compare_static_recon)
fi
# Extra infer_i2v.py argparse flags from a wrapper script. Must land before the
# `--` below (everything after it is parsed by Hydra, not argparse) — this is why
# they can't just be appended as "$@". infer_e5_scale.sh uses it for
# --static_hint_scales. Word-split on purpose: it carries several tokens.
# shellcheck disable=SC2206
EXTRA_INFER_ARGS_ARR=(${EXTRA_INFER_ARGS:-})

# Negative-prompt CFG is off by default for this experiment. train_e5.sh trains with
# text.dropout_rate=1.0, so the model has never seen a non-zero caption embedding —
# and get_condition_with_negative_prompt forces TextAttr to dropout 0.0 in *both* CFG
# branches, i.e. it would put out-of-distribution text on both sides. It does not break
# the static-recon axis (non-text embedders still follow the dropout_rate > 1e-4 rule,
# so the hint is still dropped in uncond), it just adds a meaningless second axis.
# Set NEGATIVE_PROMPT=1 for a checkpoint that was trained with text conditioning.
NEGATIVE_PROMPT="${NEGATIVE_PROMPT:-0}"
if [[ "${NEGATIVE_PROMPT}" == "1" ]]; then
  PROMPT_ARGS=(--use_negative_prompt)
else
  PROMPT_ARGS=(--no_negative_prompt)
fi

# 2, not the earlier 3. With text fully dropped and hdmap always on, static-recon is the
# only embedder with a non-zero dropout rate, so the CFG delta *is* the hint's
# contribution — dense and spatially structured, and it saturates under extrapolation
# earlier than a global text delta did. Amplification belongs to --static_hint_scales.
GUIDANCE="${GUIDANCE:-2}"

python -m torch.distributed.run \
  --nproc_per_node="${TORCHRUN_NPROC}" \
  --master_port="${TORCHRUN_PORT}" \
  "${RUN_JOBS_DIR}/infer_i2v.py" \
  --experiment "${HYDRA_EXPERIMENT}" \
  --ckpt_path "${CKPT_PATH}" \
  --context_parallel_size "${RENDER_CP}" \
  --input_is_train_data \
  --max_samples "${MAX_SAMPLES:-1}" \
  --num_conditional_frames "${NUM_CONDITIONAL_FRAMES:-1}" \
  --guidance "${GUIDANCE}" \
  --fps "${FPS:-10}" \
  --save_root "${SAVE_ROOT}" \
  --save_output_for_viz \
  "${PROMPT_ARGS[@]}" \
  "${COMPARE_ARGS[@]}" \
  "${EXTRA_INFER_ARGS_ARR[@]}" \
  -- \
  dataloader_train.data_root="${DATA_ROOT}" \
  dataloader_train.augmentation_config.resolution_hw=[704,1280] \
  dataloader_train.augmentation_config.fps_downsample_factor=1 \
  model_parallel.context_parallel_size="${RENDER_CP}" \
  dataloader_train.val_holdout_frac=1.0 \
  "$@"
