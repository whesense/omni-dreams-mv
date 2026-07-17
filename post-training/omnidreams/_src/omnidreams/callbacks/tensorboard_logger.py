# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Minimal TensorBoard logging callback.

Writes scalars (loss, lr) to ``<job.path_local>/tensorboard`` on rank 0.
Add it to an experiment's ``trainer.callbacks`` dict, e.g.::

    from omnidreams._src.imaginaire.lazy_config import LazyCall as L
    from omnidreams._src.omnidreams.callbacks.tensorboard_logger import TensorBoardLogger
    ...
    trainer=dict(callbacks=dict(tensorboard=L(TensorBoardLogger)(every_n=10)))
"""

import os

import torch

from omnidreams._src.imaginaire.model import ImaginaireModel
from omnidreams._src.imaginaire.utils import log
from omnidreams._src.imaginaire.utils.callback import Callback
from omnidreams._src.imaginaire.utils.distributed import rank0_only


class TensorBoardLogger(Callback):
    """Logs training scalars to TensorBoard every ``every_n`` iterations (rank 0 only)."""

    def __init__(self, *args, every_n: int = 10, subdir: str = "tensorboard", **kwargs):
        super().__init__(*args, **kwargs)
        self.every_n = every_n
        self.subdir = subdir
        self.writer = None

    @rank0_only
    def on_train_start(self, model: ImaginaireModel, iteration: int = 0) -> None:
        from torch.utils.tensorboard import SummaryWriter

        logdir = os.path.join(self.config.job.path_local, self.subdir)
        os.makedirs(logdir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=logdir)
        log.info(f"TensorBoardLogger: writing scalars to {logdir}")

    @rank0_only
    def on_training_step_end(
        self,
        model: ImaginaireModel,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if self.writer is None or (iteration % self.every_n != 0):
            return
        self.writer.add_scalar("train/loss", loss.item(), iteration)
        # Learning rate (best-effort; skip silently if unavailable).
        try:
            lr = self.trainer.scheduler.get_last_lr()[0]
            self.writer.add_scalar("train/lr", lr, iteration)
        except Exception:
            pass
        self.writer.flush()

    @rank0_only
    def on_validation_end(self, model: ImaginaireModel, iteration: int = 0) -> None:
        # If the trainer exposes an aggregated val loss, log it here.
        val_loss = getattr(self.trainer, "last_val_loss", None)
        if self.writer is not None and val_loss is not None:
            self.writer.add_scalar("val/loss", float(val_loss), iteration)
            self.writer.flush()

    @rank0_only
    def on_train_end(self, model: ImaginaireModel, iteration: int = 0) -> None:
        if self.writer is not None:
            self.writer.close()
            self.writer = None
