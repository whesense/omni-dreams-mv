#!/usr/bin/env bash

set -euo pipefail
: "${TRITON_CACHE_BASE:=/tmp/triton_${SLURM_JOB_ID:-$PPID}}"
if [[ -z "${LOCAL_RANK:-}" ]]; then
  echo "ERROR: LOCAL_RANK is required; run this wrapper via torchrun." >&2
  exit 2
fi
export TRITON_CACHE_DIR="${TRITON_CACHE_BASE}_${LOCAL_RANK}"
mkdir -p "$TRITON_CACHE_DIR"
exec "$@"