# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
ControlBranchStats callback.

The HD-map branch enters the video tokens as `x + control_gate * patch_embed(map)`
(`networks/bidirectional_crossview_hdmap_cosmos.py:136-139`, and the causal twin in
`networks/causal_crossview_hdmap_cosmos.py`). `control_gate` starts at exactly zero
(`:56-57`), so at initialisation the branch is a no-op and the gradient reaching
`additional_patch_embedding` is zero as well: the gate has to move first, and if it
does not move, the whole branch is dead while the loss still looks healthy.

This is the cheapest diagnostic for stage 1c and 2a phase B — no forward pass, just a
parameter read. See docs/validation.md section 1.7.
"""

import json
import os
from typing import Optional

import torch
import wandb

from omnidreams._src.imaginaire.callbacks.every_n import EveryN
from omnidreams._src.imaginaire.model import ImaginaireModel
from omnidreams._src.imaginaire.trainer import ImaginaireTrainer
from omnidreams._src.imaginaire.utils import distributed, log


def _gather(tensor: torch.Tensor) -> torch.Tensor:
    """Materialise a possibly-sharded (DTensor) parameter on every rank."""
    full_tensor = getattr(tensor, "full_tensor", None)
    return full_tensor() if callable(full_tensor) else tensor


class ControlBranchStats(EveryN):
    """
    Logs the magnitude of the HD-map control branch.

    Three numbers, because the first two can move in opposite directions and cancel:

    - `control_gate` — the scalar gate. Still ~0 after a few thousand steps at lr 3e-5
      means the map never started influencing the output.
    - `hdmap_embed_norm` — the L2 norm of `additional_patch_embedding`.
    - `control_effective` — |gate| * norm, the quantity that actually scales the
      injected signal.

    A rising gate is a necessary but not sufficient condition: it says the map changes
    the output, not that it changes it sensibly. The map-ablation metric answers that
    (docs/validation.md section 2.6).

    Args:
        every_n: Logging period in iterations.
        dump_jsonl: Append one JSON line per call under `job.path_local`.
        jsonl_name: File name for that dump, relative to `job.path_local`.
    """

    def __init__(
        self,
        every_n: int = 100,
        step_size: int = 1,
        barrier_after_run: bool = True,
        run_at_start: bool = True,
        dump_jsonl: bool = True,
        jsonl_name: str = "control_branch.jsonl",
    ) -> None:
        super().__init__(
            every_n=every_n,
            step_size=step_size,
            barrier_after_run=barrier_after_run,
            run_at_start=run_at_start,
        )
        self.dump_jsonl = dump_jsonl
        self.jsonl_name = jsonl_name
        self._warned = False

    @torch.no_grad()
    def every_n_impl(
        self,
        trainer: ImaginaireTrainer,
        model: ImaginaireModel,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int,
    ) -> None:
        stats = self._collect(model)
        if stats is None:
            return
        if not distributed.is_rank0():
            return

        log.info(
            f"[iter {iteration}] control_gate={stats['control_gate']:+.6f} "
            f"|W_hdmap|={stats['hdmap_embed_norm']:.4f} "
            f"effective={stats['control_effective']:.6f}"
        )
        if wandb.run is not None:
            wandb.log({f"control/{k}": v for k, v in stats.items()}, step=iteration)
        if self.dump_jsonl:
            self._append_jsonl(iteration, stats)

    def _collect(self, model: ImaginaireModel) -> Optional[dict]:
        net = getattr(model, "net", None)
        if net is None or not getattr(net, "use_control_gate", False):
            if not self._warned:
                log.info("ControlBranchStats: net has no control gate; the callback will stay idle.")
                self._warned = True
            return None

        gate = _gather(net.control_gate).detach().float().reshape(-1)[0].item()
        squared = torch.zeros((), device=net.control_gate.device, dtype=torch.float32)
        for param in net.additional_patch_embedding.parameters():
            squared = squared + _gather(param).detach().float().pow(2).sum()
        embed_norm = squared.sqrt().item()

        return {
            "control_gate": gate,
            "hdmap_embed_norm": embed_norm,
            "control_effective": abs(gate) * embed_norm,
        }

    def _append_jsonl(self, iteration: int, stats: dict) -> None:
        job = getattr(getattr(self, "config", None), "job", None)
        if job is None:
            return
        path = os.path.join(job.path_local, self.jsonl_name)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a") as fp:
                fp.write(json.dumps({"iteration": iteration, **stats}) + "\n")
        except OSError as e:
            log.warning(f"Failed to append control branch stats to {path}: {e}")
