#!/usr/bin/env bash

if [ -z "${BASH_VERSION:-}" ]; then
  exec /bin/bash "$0" "$@"
fi

# E5 with/without static-hint compare (thin wrapper over infer_e5.sh).
#
# Default: one val scene, two generations at identical seed / guidance / steps —
# static-hint scale 0 (without) and 1 (with). Output strip:
#   GT | HD-map | static-recon | without static hint | with static hint
#
# Scale 0 is exactly the "without static-recon" ablation: the hint PatchEmbed is
# bias-free, so a zeroed contribution == a zeroed latent. The scale is
# inference-only (plain float on the net); training / checkpoints are untouched.
#
# To run a real strength sweep instead, pass more scales, e.g.
#   STATIC_SCALES="0 1 2 3" bash run_jobs/infer_e5_scale.sh
# Every other knob of infer_e5.sh still applies (CKPT_ITER, DATA_ROOT, GUIDANCE, ...).
#
# Usage:
#   bash run_jobs/infer_e5_scale.sh                       # scene 1, without + with
#   SAMPLE_INDICES="1 7" CKPT_ITER=4000 bash run_jobs/infer_e5_scale.sh

RUN_JOBS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 0 = without static hint, 1 = with. Add more values for a strength sweep.
STATIC_SCALES="${STATIC_SCALES:-0 1}"

# Checkpoint: infer_e5.sh defaults to the newest one (latest_checkpoint.txt).
# Pass CKPT_ITER=4000 through to pin a specific iteration instead.

# One scene by default (idx 1 = train_e5.sh viz callback's VIZ_IDX). Override via
# SAMPLE_INDICES; each scene costs one full generation per scale.
export SAMPLE_INDICES="${SAMPLE_INDICES:-1}"

# 3 source panels + one per scale → 5 columns at the default; 5 x 512 = 2560 px, under
# H.264's ~4096 max frame width. Drop PANEL_WIDTH if you add more scales.
export PANEL_WIDTH="${PANEL_WIDTH:-512}"

# Own output directory so this doesn't mix into infer_val/ (or its scenes.tsv).
export SAVE_SUBDIR="${SAVE_SUBDIR:-infer_scale_sweep}"

# Guidance must stay fixed across the row: it multiplies the whole CFG delta, so
# varying it alongside the scale would confound the two.
export GUIDANCE="${GUIDANCE:-2}"

export COMPARE_STATIC_RECON=1
export EXTRA_INFER_ARGS="--static_hint_scales ${STATIC_SCALES}"

echo "[$(hostname)] static-hint compare: scales='${STATIC_SCALES}' scenes='${SAMPLE_INDICES}' guidance=${GUIDANCE}"

exec bash "${RUN_JOBS_DIR}/infer_e5.sh" "$@"
