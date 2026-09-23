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

# MPI wrapper around torchrun_smoke.sh, for clusters that start one MPI process
# per node. Each rank stages the environment and then hands off to the same
# launcher the single-node and Slurm paths use.
#
# Usage (one MPI process per node, from the repo root):
#   OMNI_ROOT=/abs/path/to/repo EXPERIMENT=4 \
#     mpirun -npernode 1 bash samples/post-training/launch_mpi.sh [hydra-overrides...]

set -euo pipefail

: "${OMNI_ROOT:?set OMNI_ROOT to the repo checkout}"
: "${OMNI_CACHE_DIR:?set OMNI_CACHE_DIR to a shared cache directory}"
EXPERIMENT="${EXPERIMENT:-1}"

cd "$OMNI_ROOT"

export OMNI_CACHE_DIR
export HF_HOME="${HF_HOME:-$OMNI_CACHE_DIR/huggingface}"
export TMPDIR="${TMPDIR:-$OMNI_CACHE_DIR/tmp}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$OMNI_CACHE_DIR/uv}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
mkdir -p "$OMNI_CACHE_DIR" "$HF_HOME" "$TMPDIR" "$UV_CACHE_DIR"

[[ -s "$HF_HOME/token" ]] || {
  echo "ERROR: Hugging Face token file not found at $HF_HOME/token" >&2
  exit 2
}

if [[ -n "${OMPI_COMM_WORLD_LOCAL_RANK:-}" && "${OMPI_COMM_WORLD_LOCAL_RANK}" != "0" ]]; then
  echo "ERROR: launch with one MPI process per node (got OMPI_COMM_WORLD_LOCAL_RANK=${OMPI_COMM_WORLD_LOCAL_RANK})" >&2
  exit 2
fi

export NNODES="${NNODES:-${OMPI_COMM_WORLD_SIZE:-1}}"
export NODE_RANK="${NODE_RANK:-${OMPI_COMM_WORLD_RANK:-0}}"
export MASTER_PORT="${MASTER_PORT:-12341}"
export NPROC="${NPROC:-$(nvidia-smi -L | grep -c '^GPU')}"

if [[ -z "${MASTER_ADDR:-}" && -n "${OMPI_MCA_orte_hnp_uri:-}" ]]; then
  MASTER_ADDR="${OMPI_MCA_orte_hnp_uri#*tcp://}"
  MASTER_ADDR="${MASTER_ADDR%%,*}"
  MASTER_ADDR="${MASTER_ADDR%:*}"
fi
if (( NNODES > 1 )); then
  : "${MASTER_ADDR:?MASTER_ADDR is unset and could not be discovered from the MPI environment}"
  export MASTER_ADDR
fi

# Conservative cluster defaults; override from the job environment if needed.
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-1800}"

# Per-node, per-job Triton cache base; torchrun_smoke.sh's wrapper appends the local rank.
export TRITON_CACHE_BASE="${TRITON_CACHE_BASE:-$TMPDIR/triton_${MASTER_PORT}_${NODE_RANK}}"

# Rank 0 stages checkpoints and the dataset first; the others wait on the marker
# and then run setup_env.sh themselves for their node-local symlinks and venv paths.
SETUP_DONE_MARKER="$OMNI_CACHE_DIR/.setup_env_${MASTER_PORT}_${NNODES}_done"
if [[ "$NODE_RANK" == "0" ]]; then
  rm -f "$SETUP_DONE_MARKER"
  bash samples/post-training/setup_env.sh
  touch "$SETUP_DONE_MARKER"
elif (( NNODES > 1 )); then
  echo "[$(hostname)] waiting for rank 0 setup marker"
  for _ in $(seq 1 "${OMNI_SETUP_WAIT_SECONDS:-7200}"); do
    [[ -f "$SETUP_DONE_MARKER" ]] && break
    sleep 1
  done
  [[ -f "$SETUP_DONE_MARKER" ]] || { echo "ERROR: timed out waiting for $SETUP_DONE_MARKER" >&2; exit 2; }
  bash samples/post-training/setup_env.sh
fi

echo "[$(hostname)] experiment=$EXPERIMENT nnodes=$NNODES node_rank=$NODE_RANK nproc=$NPROC master=${MASTER_ADDR:-127.0.0.1}:$MASTER_PORT"

exec bash samples/post-training/torchrun_smoke.sh "$EXPERIMENT" "$@"
