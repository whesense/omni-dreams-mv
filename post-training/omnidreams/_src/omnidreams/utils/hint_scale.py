# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Runtime helpers shared by both hdmap/static-recon conditioned DiTs.

Two things live here, both about the same question — how loud is a hint branch:
a strength knob (``hint_scale``) and a diagnostic (``log_hint_ratios``).

Strength knob
-------------

Both hdmap-conditioned nets (``MinimalV1LVGDiTHdmapConcat`` for the bidirectional
teacher, ``CosmosCausalHdmapDiT`` for the causal student) keep a plain
``hint_scales: dict[str, float]`` that ``_add_hint_embeddings`` reads per hint key.
Nothing here is trained or checkpointed, and the 1.0 default leaves the forward
pass bit-identical — it exists so a *trained* model can have one hint turned up or
down, which is what makes "is the branch weak, or just quiet?" answerable without
retraining.

Lives in the release tree rather than in ``run_jobs/`` because both the batch
inference CLI and the in-training validation callback need it, and a callback
cannot import from ``run_jobs/``.

Diagnostic
----------
``log_hint_ratios`` reports ``||hint_emb|| / ||x||`` per hint key. A hint
branch that starts zero-initialised and trains at the backbone's learning rate can
spend an entire short run at a ratio of ~1e-3, which looks identical from the
outside to "the branch learned nothing useful" — but is a very different problem
with a very different fix. This is the cheapest way to tell the two apart.
"""

from __future__ import annotations

import contextlib

import torch

from omnidreams._src.imaginaire.utils import log

STATIC_RECON_KEY = "control_input_static_recon"


@contextlib.contextmanager
def hint_scale(model, scale: float, hint_key: str = STATIC_RECON_KEY):
    """Temporarily scale one hint branch's contribution. Restored on exit.

    Restoring matters: a sweep reuses the same live model for every panel, so a
    leaked scale would silently contaminate the next sample (and, from the
    in-training callback, the next training step).
    """
    net = getattr(model, "net", None)
    scales = getattr(net, "hint_scales", None)
    if scales is None:
        raise RuntimeError(
            f"net {type(net).__name__} has no `hint_scales`: this checkout predates hint-scale "
            "support. Failing loudly rather than rendering a sweep of identical panels — check "
            "OMNI_ROOT points at the tree that has it."
        )
    prev = dict(scales)
    scales[hint_key] = float(scale)
    try:
        yield
    finally:
        scales.clear()
        scales.update(prev)


def hint_log_due(net) -> bool:
    """Whether this forward should report hint magnitudes, advancing the counter.

    Training calls only: the sampling loop calls forward tens of times per generated
    clip, which would drown the log and measure a different thing anyway. Set
    ``hint_log_every=0`` to disable.

    The grad check has to happen outside any ``torch.no_grad()`` block — a ``no_grad``
    decorator around it would make ``is_grad_enabled()`` unconditionally False and
    silently disable the log everywhere.
    """
    every = getattr(net, "hint_log_every", 0)
    if not every or not torch.is_grad_enabled():
        return False
    count = getattr(net, "_hint_log_counter", 0)
    net._hint_log_counter = count + 1
    return count % every == 0


def tensor_norm(tensor: torch.Tensor) -> float:
    """Local L2 norm as a float.

    On a sharded activation this is one rank's slice, which is what we want: a relative
    magnitude read, not a reduction anyone consumes. Costs a GPU sync, so only call it
    when ``hint_log_due`` said so.
    """
    with torch.no_grad():
        return float(tensor.detach().float().norm())


def log_hint_ratios(net, x_norm: float, hint_norms: dict[str, float]) -> None:
    """Log ``||hint|| / ||x||`` per hint key.

    Norms are collected one at a time as each branch is computed, rather than from a
    dict of live embeddings — holding every hint embedding at once just to measure it
    would add a full activation tensor per extra hint to the peak.
    """
    if not hint_norms or not x_norm:
        return
    ratios = " ".join(f"{key}={value / x_norm:.4g}" for key, value in hint_norms.items())
    log.info(f"[hint] step~{getattr(net, '_hint_log_counter', 0)} ||hint||/||x||: {ratios}")
