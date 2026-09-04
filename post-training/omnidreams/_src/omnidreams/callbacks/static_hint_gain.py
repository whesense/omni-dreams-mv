# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Log how much the static-recon hint is actually worth, as one number per round.

``CausalJointCosmosModel.validation_step`` runs the same validation forward twice —
once normally, once with the static-recon branch silenced — and puts both losses in
its ``output_batch``. Nothing in the default callback set consumes ``output_batch``
from validation, so this callback accumulates the pair across the round's val steps,
reduces it across ranks and logs the average and the gap.

The gap (``val_flow_loss_no_static - val_flow_loss``) is the decision metric for the
static-recon experiments: it says whether the model is *using* the hint, which sample
strips cannot, because a strip can look fine while the branch contributes nothing.
A gap that stays near zero as training progresses means the branch is being ignored,
and no amount of tuning the inference-time scale will change that.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import wandb

from omnidreams._src.imaginaire.model import ImaginaireModel
from omnidreams._src.imaginaire.utils import distributed, log
from omnidreams._src.imaginaire.utils.callback import Callback


class StaticHintGainLog(Callback):
    """Accumulate and log val_flow_loss vs val_flow_loss_no_static."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._sums: torch.Tensor | None = None
        self._count: torch.Tensor | None = None

    def on_validation_start(self, model, dataloader_val, iteration: int = 0) -> None:
        if not self.enabled:
            return
        # [with_static, without_static] in one tensor so a single all_reduce covers both.
        self._sums = torch.zeros(2, device="cuda", dtype=torch.float64)
        self._count = torch.zeros(1, device="cuda", dtype=torch.float64)

    def on_validation_step_end(
        self,
        model: ImaginaireModel,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if not self.enabled or self._sums is None:
            return
        # Absent for every experiment without a static-recon branch — stay silent there.
        if "val_flow_loss_no_static" not in output_batch:
            return
        with_static = output_batch["val_flow_loss"].detach().to(torch.float64)
        without_static = output_batch["val_flow_loss_no_static"].detach().to(torch.float64)
        if not (torch.isfinite(with_static) and torch.isfinite(without_static)):
            return
        self._sums += torch.stack([with_static, without_static]).to(self._sums.device)
        self._count += 1

    def on_validation_end(self, model: ImaginaireModel, iteration: int = 0) -> None:
        if not self.enabled or self._sums is None or self._count is None:
            return
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(self._sums, op=dist.ReduceOp.SUM)
            dist.all_reduce(self._count, op=dist.ReduceOp.SUM)
        n = self._count.item()
        if n <= 0:
            return
        with_static, without_static = (self._sums / n).tolist()
        gain = without_static - with_static
        # Relative form is the one that stays readable as the absolute loss drifts down
        # over training.
        rel = gain / with_static if with_static else float("nan")
        if distributed.is_rank0():
            log.critical(
                f"[static-hint] iter {iteration}: val_flow_loss={with_static:.6f} "
                f"no_static={without_static:.6f} gain={gain:+.6f} ({rel:+.2%})"
            )
            if wandb.run is not None:
                wandb.log(
                    {
                        "val/flow_loss_with_static": with_static,
                        "val/flow_loss_no_static": without_static,
                        "val/static_hint_gain": gain,
                        "val/static_hint_gain_rel": rel,
                    },
                    step=iteration,
                )
