import json
import os
from typing import Dict

import torch
import torch.distributed as dist
import wandb

from omnidreams._src.imaginaire.model import ImaginaireModel
from omnidreams._src.imaginaire.utils import distributed, log
from omnidreams._src.imaginaire.utils.callback import Callback

VAL_INDEX_KEY = "_val_index"


class ValLossComputation(Callback):
    """
    Averages the validation metrics produced by `model.validation_step`.

    Every scalar entry of the returned `output_batch` becomes its own series, so the
    per-timestep losses (`val/loss@t0.10`, ...) can be read separately — a single
    averaged number mixes layout errors at high noise with texture errors at low noise
    and moves for either reason (docs/validation.md section 1.6).

    Args:
        enabled: Whether to aggregate at all (default: True).
        dump_jsonl: Append one JSON line per validation run under `job.path_local`.
            On by default because wandb is disabled in this project's launch scripts
            (`scripts/train.sh:70-71`), which would otherwise leave no record.
        jsonl_name: File name for that dump, relative to `job.path_local`.
    """

    def __init__(self, enabled: bool = True, dump_jsonl: bool = True, jsonl_name: str = "val_metrics.jsonl"):
        self.enabled = enabled
        self.dump_jsonl = dump_jsonl
        self.jsonl_name = jsonl_name

        self._sums: Dict[str, torch.Tensor] = {}
        self._count = torch.tensor(0)
        self._step = 0

    def on_validation_start(
        self, model: ImaginaireModel, dataloader_val: torch.utils.data.DataLoader, iteration: int = 0
    ) -> None:
        self._sums = {}
        self._count = torch.tensor(0, device="cuda")
        self._step = 0

    def on_validation_step_start(
        self, model: ImaginaireModel, data_batch: dict[str, torch.Tensor], iteration: int = 0
    ) -> None:
        """Tag the batch with its position in the split so the model can seed its noise on it.

        The val loader does not shuffle (`datasets/local_multiview.py:339,348`) and pins the
        window start (`:197`), so the same index means the same clip on every checkpoint.
        """
        if not self.enabled:
            return
        data_batch[VAL_INDEX_KEY] = self._step
        self._step += 1

    def on_validation_step_end(
        self,
        model: ImaginaireModel,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if not self.enabled:
            return

        for key, value in output_batch.items():
            if isinstance(value, torch.Tensor):
                if value.numel() != 1:
                    continue
                value = value.detach().float().reshape(())
            elif isinstance(value, (int, float)):
                value = torch.tensor(float(value), device="cuda")
            else:
                continue
            if not torch.isfinite(value):
                log.warning(f"Skipping non-finite validation metric {key} at iteration {iteration}")
                continue
            if key not in self._sums:
                self._sums[key] = torch.zeros((), device="cuda")
            self._sums[key] += value.to(device="cuda")
        self._count += 1

    def on_validation_end(self, model: ImaginaireModel, iteration: int = 0) -> None:
        if not self.enabled:
            return

        # A rank with no batches would have no keys to reduce and would hang the collective
        # below, so check for that first with a reduction that needs no agreed key set.
        min_count = self._count.clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(min_count, op=dist.ReduceOp.MIN)
        if min_count.item() == 0:
            log.warning("Validation produced no batches on at least one rank; skipping aggregation.")
            return

        keys = sorted(self._sums.keys())
        stacked = torch.stack([self._sums[k] for k in keys])
        count = self._count.clone().float()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(stacked, op=dist.ReduceOp.SUM)
            dist.all_reduce(count, op=dist.ReduceOp.SUM)
        means = {k: (stacked[i] / count).item() for i, k in enumerate(keys)}

        if not distributed.is_rank0():
            return

        pretty = "  ".join(f"{k}={v:.6f}" for k, v in means.items())
        log.info(f"Validation at iteration {iteration}: {pretty}")

        if wandb.run is not None:
            wandb.log(means, step=iteration)

        if self.dump_jsonl:
            self._append_jsonl(iteration, means)

    def _append_jsonl(self, iteration: int, means: Dict[str, float]) -> None:
        job = getattr(getattr(self, "config", None), "job", None)
        if job is None:
            log.warning("ValLossComputation has no config attached; skipping the JSONL dump.")
            return
        path = os.path.join(job.path_local, self.jsonl_name)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a") as fp:
                fp.write(json.dumps({"iteration": iteration, **means}) + "\n")
        except OSError as e:
            log.warning(f"Failed to append validation metrics to {path}: {e}")
