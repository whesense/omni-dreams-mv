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

# Env-setup wrapper around visualize_val.py, mirroring torchrun_smoke.sh's
# venv-activation / PYTHONPATH conventions so you only have to pass the two
# things that vary: the checkpoint and the val data root.
#
# Usage (from repo root):
#   bash samples/post-training/visualize_val.sh <ckpt_path> <val_data_root> [extra python args...]
#
# Prereq: setup_env.sh has run (venv built). Runs single-GPU by default
# (context_parallel_size=1); pass --context_parallel_size N plus wrap the
# whole invocation in torchrun yourself if you need CP>1.

set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <ckpt_path> <val_data_root> [extra python args...]" >&2
  exit 2
fi

CKPT_PATH="$1"
VAL_DATA_ROOT="$2"
shift 2
EXTRA_ARGS=("$@")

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

python "$SCRIPT_DIR/visualize_val.py" \
  --ckpt_path "$CKPT_PATH" \
  --val_data_root "$VAL_DATA_ROOT" \
  "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
