#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Generate one scene from a trained checkpoint — the quickest end-to-end check
# that a checkpoint loads and conditions on both hints.
#
# Usage (from the repo root):
#   CKPT=/abs/path/to/checkpoints/iter_000010000 \
#     bash samples/post-training/infer_scene.sh \
#       dataloader_train.data_root=/abs/path/to/val
#
# Trailing args are Hydra overrides on the experiment config. Output goes to
# $SAVE_ROOT (default results/infer_scene): the generated clip, plus an
# hdmap | static-recon | generated stack.
#
# Prereq: setup_env.sh has run (venv built, checkpoints staged).

set -euo pipefail

: "${CKPT:?set CKPT to a checkpoint directory or .pt file}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-teacher_cosmos2_2B_single_view_t24_hdmap_static_recon_vae}"
SAVE_ROOT="${SAVE_ROOT:-results/infer_scene}"
NPROC="${NPROC:-1}"
MASTER_PORT="${MASTER_PORT:-12342}"
NUM_STEPS="${NUM_STEPS:-35}"
GUIDANCE="${GUIDANCE:-2}"
NUM_CONDITIONAL_FRAMES="${NUM_CONDITIONAL_FRAMES:-1}"
SEED="${SEED:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REL="${OMNI_RELEASE_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)/post-training}"

[[ -f "$REL/.venv/bin/activate" ]] || {
  echo "ERROR: venv not built at $REL/.venv. Run setup_env.sh first." >&2; exit 1
}

export REL
# shellcheck disable=SC1091
source "$SCRIPT_DIR/_env.sh"
# shellcheck disable=SC1091
source "$REL/.venv/bin/activate"
cd "$REL"

export PYTHONPATH="$REL/packages/cosmos-cuda:$REL/packages/cosmos-oss:$REL${PYTHONPATH:+:$PYTHONPATH}"

python -m torch.distributed.run \
  --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
  -m omnidreams._src.omnidreams.inference.inference_i2v \
  --experiment "$EXPERIMENT_NAME" \
  --ckpt_path "$CKPT" \
  --context_parallel_size "$NPROC" \
  --input_is_train_data \
  --max_samples 1 \
  --num_conditional_frames "$NUM_CONDITIONAL_FRAMES" \
  --num_steps "$NUM_STEPS" \
  --guidance "$GUIDANCE" \
  --seed "$SEED" \
  --save_root "$SAVE_ROOT" \
  --save_output_for_viz \
  -- \
  model_parallel.context_parallel_size="$NPROC" \
  dataloader_train.val_holdout_frac=1.0 \
  "$@"
