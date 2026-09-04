#!/usr/bin/env bash

if [ -z "${BASH_VERSION:-}" ]; then
  exec /bin/bash "$0" "$@"
fi

# E5 static-recon *strength* sweep — renders one clip per static-hint scale so the
# question "is the background not coming from static because the branch is weak, or
# because it is never turned up loud enough?" can be answered without retraining.
#
# What it does: for one val scene, generates the same clip N times with identical
# seed / guidance / steps, varying only the multiplier on the static-recon branch's
# contribution inside the DiT (MinimalV1LVGDiTHdmapConcat.hint_scales, read by
# _add_hint_embeddings — a ControlNet-style conditioning scale). Output is one
# labelled strip: GT | HD-map | static-recon | generated x0 | x1 | x2 | x3.
#
# How to read it:
#   * background follows static-recon as the scale rises -> the branch learned usable
#     features and is simply too quiet. Worth pursuing per-block re-injection and a
#     higher static share of the guidance delta.
#   * artefacts grow but the background stays the model's own -> the branch's
#     representation is weak; turning it up won't fix that, fix the branch instead.
#   * no visible change at all across the row -> either the branch is dead, or the
#     scale isn't reaching the net (the script fails loudly for the latter).
#
# Scale 0 is exactly the existing "without static-recon" ablation: the hint PatchEmbed
# is bias-free, so a zeroed contribution is indistinguishable from a zeroed latent.
# That's why the sweep replaces the with/without pair instead of adding to it.
#
# The scale is inference-only — a plain float attribute, not a parameter. Nothing is
# trained, nothing is written to the checkpoint, and the 1.0 default keeps the
# training forward pass bit-identical. The running train_e5.sh job is untouched.
#
# This is a thin wrapper over infer_e5.sh: checkpoint resolution, cluster env,
# venv activation and the Hydra overrides all live there, so the two can't drift.
# Every knob of infer_e5.sh still applies (CKPT_ITER, DATA_ROOT, GUIDANCE, ...).
#
# Usage:
#   bash run_jobs/infer_e5_scale.sh                       # scene 1, scales 0 1 2 3
#   STATIC_SCALES="0 1 3 5" bash run_jobs/infer_e5_scale.sh
#   SAMPLE_INDICES="1 7" CKPT_ITER=4000 bash run_jobs/infer_e5_scale.sh

RUN_JOBS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Multipliers on the static-recon branch. Keep 0 and 1 in the list: they are the
# reference points the rest of the row is read against.
STATIC_SCALES="${STATIC_SCALES:-0 1 2 3}"

# Checkpoint: infer_e5.sh now defaults to the newest one (latest_checkpoint.txt),
# which is what this sweep wants — it is meant to be run against training in
# progress. Pass CKPT_ITER=4000 through to pin a specific iteration instead.

# One scene by default. The sweep costs one full generation per scale, so a 20-scene
# scan at 4 scales would be 80 clips. Index 1 is the scene train_e5.sh's viz callback
# already renders (VIZ_IDX=1); pick others from infer_val/scenes.tsv.
export SAMPLE_INDICES="${SAMPLE_INDICES:-1}"

# 3 source panels + one per scale. At 4 scales that is 7 columns; 384 keeps the row
# near 2.7k px, well under the H.264 max frame width (~4096).
export PANEL_WIDTH="${PANEL_WIDTH:-384}"

# Own output directory so the sweep doesn't mix into infer_val/ (and doesn't append
# to its scenes.tsv).
export SAVE_SUBDIR="${SAVE_SUBDIR:-infer_scale_sweep}"

# Guidance must stay fixed across the row for the comparison to mean anything: it
# multiplies the whole (text + static) CFG delta, so varying it alongside the scale
# would confound the two. Override it if you want, but override it for the whole run.
export GUIDANCE="${GUIDANCE:-2}"

export COMPARE_STATIC_RECON=1
export EXTRA_INFER_ARGS="--static_hint_scales ${STATIC_SCALES}"

echo "[$(hostname)] static-recon scale sweep: scales='${STATIC_SCALES}' scenes='${SAMPLE_INDICES}' guidance=${GUIDANCE}"

exec bash "${RUN_JOBS_DIR}/infer_e5.sh" "$@"
