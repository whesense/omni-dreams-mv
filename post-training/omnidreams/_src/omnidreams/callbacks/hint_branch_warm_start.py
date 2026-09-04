# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Warm-start a freshly-added, zero-initialised hint branch from ``x_embedder``.

A new hint modality (e.g. ``control_input_static_recon``) is added as a separate
zero-initialised ``PatchEmbed`` under ``additional_hint_patch_embeddings`` — a
ControlNet zero-conv, a strict no-op at load time. That is the right *safety*
property, but it leaves the branch with no information about what it should be
projecting: it has to discover from scratch that the useful map from a 16-channel
latent into token space is one the model already has.

What this callback is for is that direction, and explicitly NOT the branch's
magnitude — read the two apart, because the arguments look alike. The hint latent
and the video latent are produced by *the same* ``encode()`` call
(``predict2/models/text2world_model.py``: ``tokenizer.encode(state) * sigma_data``),
so they live in the same 16-channel space, and ``x_embedder`` is exactly the
learned projection from that space into token space. Copying its video-latent
columns into the hint branch makes the hint enter as a faint copy of an image
token the model already understands, rather than as a direction it must first find.

Choosing ``scale`` — read this before enabling it. The seed is not a weak version of
the trained branch; it is a direct injection of a clean latent into the noisy input.
Because the hint goes through the same ``encode()`` as the video latent, the forward
pass becomes ``x_embedder(xt) + scale * x_embedder_video(static_latent)``, and at high
sigma ``xt`` carries almost no signal — so the injected latent is the dominant
*coherent* component of the DiT's input long before it is large in norm. Judging
``scale`` by weight-norm ratio (0.1 looks like "a tenth of natural scale, surely
faint") is the wrong yardstick and gets this wrong: at 0.1 the untrained model simply
reproduces the hint, which is why release.py runs this at 0.01. Calibrate on the
iteration-0 validation strip — ``static x1`` should differ visibly from ``static x0``
but must not look like the static-recon panel; if it does, halve the scale.

Magnitude is otherwise somebody else's job. A zero-init branch contributes nothing until its
weights reach ``1/sqrt(fan_in)`` (~0.125 for a 16-channel hint at patch 2x2x1), and
because AdamW's step is normalised that climb takes ~``0.125/lr`` iterations
whatever the gradients look like. Seeding at ``scale=0.1`` lands at ~0.0118, under a
tenth of the target, so it removes ~10% of the climb and no more: ~20 iterations out
of ~210 at the hint param group's lr (release.py ``optimizer.hint_lr_multiplier``),
or ~400 out of ~4200 if that multiplier is off. Anyone reaching for this callback to
make a slow-growing branch train faster wants the param group instead.

Column mapping (asserted at runtime rather than trusted):
  * ``PatchEmbed`` flattens with ``Rearrange("b c (t r) (h m) (w n) -> b t h w (c r m n)")``,
    so the feature index is c-major: ``c*(r*m*n) + ...``. With ``temporal_patch=1``
    and ``spatial_patch=2`` that is ``c*4 + m_i*2 + n_i``.
  * ``x_embedder`` sees the video latent first, then the condition mask, then the
    padding mask (both nets concatenate in that order before ``x_embedder``), so
    channels 0..15 are the video latent and columns ``0..64`` of its weight are
    the hint branch's columns, in the same order.

Ordering matters: this runs in ``on_train_start``, which the trainer calls *after*
``checkpointer.load`` (``imaginaire/trainer.py``). Running it at construction time
would copy a randomly-initialised ``x_embedder``.

Idempotent by construction: it only writes a branch that is still exactly zero, so
resuming from a checkpoint whose branch has already trained leaves it untouched.
"""

from __future__ import annotations

import torch

from omnidreams._src.imaginaire.model import ImaginaireModel
from omnidreams._src.imaginaire.utils import log
from omnidreams._src.imaginaire.utils.callback import Callback
from omnidreams._src.imaginaire.utils.misc import get_local_tensor_if_DTensor


class HintBranchWarmStart(Callback):
    """Seed zero-init hint branches with a scaled copy of ``x_embedder``'s projection."""

    def __init__(
        self,
        enabled: bool = True,
        scale: float = 0.1,
        hint_keys: list[str] | None = None,
    ):
        self.enabled = enabled
        # Fraction of x_embedder's video-latent projection to copy in. NOT a "how loud
        # is the branch" dial in any intuitive sense: see the module docstring, 0.1 is
        # already enough for an untrained model to just reproduce the hint. 0.01 or less
        # if you enable this at all.
        self.scale = scale
        # None == every branch present in additional_hint_patch_embeddings.
        self.hint_keys = list(hint_keys) if hint_keys else None

    @torch.no_grad()
    def on_train_start(self, model: ImaginaireModel, iteration: int = 0) -> None:
        if not self.enabled:
            return
        try:
            self._warm_start(model)
        except Exception as e:
            # A failed warm start must not take the run down: the branch simply stays
            # zero-initialised, which is the previous (working, just slower) behaviour.
            log.exception(f"HintBranchWarmStart: skipped, {e!r}")

    def _warm_start(self, model: ImaginaireModel) -> None:
        net = getattr(model, "net", None)
        embeds = getattr(net, "additional_hint_patch_embeddings", None)
        if not embeds:
            log.info("HintBranchWarmStart: net has no additional_hint_patch_embeddings, nothing to do")
            return

        src_w = get_local_tensor_if_DTensor(net.x_embedder.proj[1].weight)
        for hint_key, embed in embeds.items():
            if self.hint_keys is not None and hint_key not in self.hint_keys:
                continue
            dst_param = embed.proj[1].weight
            dst_w = get_local_tensor_if_DTensor(dst_param)

            if not torch.all(dst_w == 0):
                log.info(f"HintBranchWarmStart: {hint_key} is already non-zero (resumed), leaving it alone")
                continue
            if dst_w.shape[0] != src_w.shape[0]:
                # Both are sharded on dim 0 (out_features) by FSDP2, so the local
                # shard rows must line up; if they don't, the slice below would be
                # copying across shards.
                raise ValueError(
                    f"{hint_key}: out-features shard mismatch, x_embedder has {src_w.shape[0]} local rows "
                    f"vs hint branch {dst_w.shape[0]} — refusing to copy across shards"
                )
            n_cols = dst_w.shape[1]
            if n_cols > src_w.shape[1]:
                raise ValueError(
                    f"{hint_key}: hint branch expects {n_cols} input features but x_embedder only has "
                    f"{src_w.shape[1]} — the c-major column mapping does not hold here"
                )

            dst_w.copy_(src_w[:, :n_cols] * self.scale)
            log.critical(
                f"HintBranchWarmStart: seeded {hint_key} from x_embedder[:, :{n_cols}] * {self.scale:g} "
                f"(local shard {tuple(dst_w.shape)}, |w|={dst_w.norm().item():.4g})"
            )
