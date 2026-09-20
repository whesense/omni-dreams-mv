# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
CrossViewStats callback: does the cross-view attention branch actually fire?

Stage 1b adds a cross-view attention module to every block. Unlike the other three
residual branches, it has **no adaLN gate** — look at the block forward
(`networks/bidirectional_crossview_cosmos.py:198-213`):

    x = x + gate_self  * attn_out      # gated
    x = x + cv_out                     # <- cross-view, ungated
    x = x + gate_cross * cross_out     # gated
    x = x + gate_mlp   * mlp_out       # gated

So the only thing holding the branch back is its zero-initialised `output_proj`
(`:92-94`), and `‖cv_out‖ / ‖x‖` is exactly the fraction of the residual stream the
branch contributes. Two measurements are reported:

* **parameters** — ‖cross_view_attn.output_proj‖ against ‖self_attn.output_proj‖ in the
  same block. Same shape, same role, already trained, so the ratio reads directly as
  "how much this branch could contribute". Costs one reduction, runs every `every_n`.
* **activations** — the real contribution ‖cv_out‖ / ‖x‖, measured with forward hooks
  during validation. Validation runs under `no_grad` on a fixed batch, so hooks fire
  once (no activation-checkpoint recompute) and the numbers are comparable between
  checkpoints.

See docs/overview.md section 6.
"""

import json
import os
from typing import Optional

import torch
import torch.distributed as dist
import wandb

from omnidreams._src.imaginaire.callbacks.every_n import EveryN
from omnidreams._src.imaginaire.model import ImaginaireModel
from omnidreams._src.imaginaire.trainer import ImaginaireTrainer
from omnidreams._src.imaginaire.utils import distributed, log


def _unwrap(module: torch.nn.Module) -> torch.nn.Module:
    """Selective activation checkpointing wraps blocks; reach the real module."""
    return getattr(module, "_checkpoint_wrapped_module", module)


def _local_sq(tensor: torch.Tensor) -> tuple[float, int]:
    """(sum of squares, element count) of the local shard of a possibly-DTensor."""
    local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
    local = local.detach().float()
    return float(local.pow(2).sum()), local.numel()


def _reduce(values: list[float]) -> list[float]:
    """Sum a list of scalars across ranks."""
    if not (dist.is_available() and dist.is_initialized()) or not values:
        return values
    t = torch.tensor(values, dtype=torch.float64, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


class CrossViewStats(EveryN):
    """
    Args:
        every_n: period, in iterations, of the parameter-side report.
        measure_activations: install forward hooks during validation and report the
            branch's actual share of the residual stream. Needs validation enabled.
        dump_jsonl: append one JSON line per report under `job.path_local`.
        jsonl_name: file name for that dump.
        per_block: include the full per-block breakdown in the dump (aggregates are
            always reported).
    """

    def __init__(
        self,
        every_n: int = 100,
        step_size: int = 1,
        barrier_after_run: bool = True,
        run_at_start: bool = True,
        measure_activations: bool = True,
        dump_jsonl: bool = True,
        jsonl_name: str = "cross_view.jsonl",
        per_block: bool = True,
    ) -> None:
        super().__init__(
            every_n=every_n,
            step_size=step_size,
            barrier_after_run=barrier_after_run,
            run_at_start=run_at_start,
        )
        self.measure_activations = measure_activations
        self.dump_jsonl = dump_jsonl
        self.jsonl_name = jsonl_name
        self.per_block = per_block

        self._handles: list = []
        self._x_sq: list[float] = []
        self._cv_sq: list[float] = []
        self._warned = False

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _blocks(model: ImaginaireModel) -> Optional[list]:
        net = getattr(model, "net", None)
        blocks = getattr(net, "blocks", None)
        if blocks is None:
            return None
        inner = [_unwrap(b) for b in blocks]
        if not all(getattr(b, "cross_view_attn", None) is not None for b in inner):
            return None
        return inner

    def _idle(self, what: str) -> None:
        if not self._warned:
            log.info(f"CrossViewStats: {what}; the callback will stay idle.")
            self._warned = True

    # -------------------------------------------------------------- parameters

    @torch.no_grad()
    def _param_stats(self, blocks: list) -> Optional[dict]:
        """‖cross_view_attn.output_proj‖ vs ‖self_attn.output_proj‖, per block."""
        cv_sq, sa_sq, cv_n = [], [], []
        for b in blocks:
            s, n = _local_sq(b.cross_view_attn.output_proj.weight)
            cv_sq.append(s)
            cv_n.append(float(n))
            s, _ = _local_sq(b.self_attn.output_proj.weight)
            sa_sq.append(s)

        # Sharding (and any replication) inflates numerator and denominator alike, so
        # the ratio survives; element counts are reduced the same way to keep the gain
        # honest as well.
        k = len(blocks)
        flat = _reduce(cv_sq + sa_sq + cv_n)
        cv_sq, sa_sq, cv_n = flat[:k], flat[k: 2 * k], flat[2 * k:]

        fan_in = blocks[0].cross_view_attn.output_proj.weight.shape[-1]
        ratios, gains = [], []
        for c, s, n in zip(cv_sq, sa_sq, cv_n):
            ratios.append((c / s) ** 0.5 if s > 0 else float("nan"))
            gains.append(((c / n) ** 0.5) * (fan_in ** 0.5) if n > 0 else float("nan"))

        out = {
            "param_ratio_mean": sum(ratios) / len(ratios),
            "param_ratio_min": min(ratios),
            "param_ratio_max": max(ratios),
            "param_gain_mean": sum(gains) / len(gains),
        }
        if self.per_block:
            out["param_ratio_per_block"] = ratios
        return out

    def _dt_bias_stats(self, blocks: list) -> Optional[dict]:
        """Mean dt_bias per dt, averaged over heads and blocks (temporal cross-view only).

        dt_bias[h, c] is the logit bias of the neighbour frame at dt = c - future; it starts at
        `dt_bias_init` for dt != 0 and at 0 for dt == 0, so a rise above the init value means the
        branch is actually pulling in other frames. FSDP shards it over heads (dim 0), columns stay
        intact, so summing locally and reducing is enough.
        """
        # the window lives either in cross_view_attn or, in the dual nets, in cross_view_temporal_attn
        name = next(
            (n for n in ("cross_view_attn", "cross_view_temporal_attn") if hasattr(getattr(blocks[0], n, None), "dt_bias")),
            None,
        )
        if name is None:
            return None
        cv = getattr(blocks[0], name)
        n_dt = cv.dt_bias.shape[1]
        sums, counts = [0.0] * n_dt, 0.0
        for b in blocks:
            mod = getattr(b, name, None)
            if mod is None:  # blocks without a window (should not happen in a real net, but stay quiet)
                continue
            w = mod.dt_bias
            w = w.to_local() if hasattr(w, "to_local") else w
            w = w.detach().float()
            if w.numel():
                sums = [s + v for s, v in zip(sums, w.sum(0).tolist())]
                counts += w.shape[0]
        flat = _reduce(sums + [counts])
        sums, counts = flat[:n_dt], flat[n_dt]
        means = [s / counts if counts else float("nan") for s in sums]
        return {f"dt_bias_mean_dt{c - cv.future}": m for c, m in enumerate(means)}

    # ------------------------------------------------------------- activations

    def on_validation_start(self, model: ImaginaireModel, dataloader_val, iteration: int = 0) -> None:
        if not self.measure_activations:
            return
        blocks = self._blocks(model)
        if blocks is None:
            return

        n = len(blocks)
        self._x_sq = [0.0] * n
        self._cv_sq = [0.0] * n
        self._handles = []

        def make_pre(i):
            def hook(_module, args):
                if args:
                    s, _ = _local_sq(args[0])
                    self._x_sq[i] += s
            return hook

        def make_post(i):
            def hook(_module, _args, output):
                out = output[0] if isinstance(output, tuple) else output
                if isinstance(out, torch.Tensor):
                    s, _ = _local_sq(out)
                    self._cv_sq[i] += s
            return hook

        for i, b in enumerate(blocks):
            # the residual stream entering the cross-view branch
            self._handles.append(b.layer_norm_cross_view_attn.register_forward_pre_hook(make_pre(i)))
            # what the branch adds to it
            self._handles.append(b.cross_view_attn.register_forward_hook(make_post(i)))

    def on_validation_end(self, model: ImaginaireModel, iteration: int = 0) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []
        if not self.measure_activations or not self._x_sq:
            return

        k = len(self._x_sq)
        flat = _reduce(self._cv_sq + self._x_sq)
        cv_sq, x_sq = flat[:k], flat[k:]
        rel = [(c / x) ** 0.5 if x > 0 else float("nan") for c, x in zip(cv_sq, x_sq)]
        self._x_sq, self._cv_sq = [], []

        stats = {
            "act_rel_mean": sum(rel) / len(rel),
            "act_rel_min": min(rel),
            "act_rel_max": max(rel),
        }
        if self.per_block:
            stats["act_rel_per_block"] = rel

        if distributed.is_rank0():
            log.info(
                f"[iter {iteration}] cross-view вклад в residual: "
                f"mean={stats['act_rel_mean']:.3e} "
                f"min={stats['act_rel_min']:.3e} max={stats['act_rel_max']:.3e}"
            )
            self._emit(iteration, {f"cross_view/{k2}": v for k2, v in stats.items() if not k2.endswith("per_block")})
            self._append_jsonl(iteration, {"kind": "activations", **stats})

    # ------------------------------------------------------------------ EveryN

    @torch.no_grad()
    def every_n_impl(
        self,
        trainer: ImaginaireTrainer,
        model: ImaginaireModel,
        data_batch: dict,
        output_batch: dict,
        loss: torch.Tensor,
        iteration: int,
    ) -> None:
        blocks = self._blocks(model)
        if blocks is None:
            self._idle("net has no cross_view_attn")
            return

        stats = self._param_stats(blocks)
        dt_stats = self._dt_bias_stats(blocks)  # collective, must run on every rank
        if stats is None or not distributed.is_rank0():
            return
        if dt_stats is not None:
            stats = {**stats, **dt_stats}
            log.info(f"[iter {iteration}] cross-view dt_bias: " + " ".join(f"{k.split('_')[-1]}={v:.3f}" for k, v in dt_stats.items()))

        log.info(
            f"[iter {iteration}] cross-view веса к self-attn: "
            f"mean={stats['param_ratio_mean']:.3e} "
            f"min={stats['param_ratio_min']:.3e} max={stats['param_ratio_max']:.3e} "
            f"gain={stats['param_gain_mean']:.3e}"
        )
        self._emit(iteration, {f"cross_view/{k}": v for k, v in stats.items() if not k.endswith("per_block")})
        self._append_jsonl(iteration, {"kind": "params", **stats})

    # ------------------------------------------------------------------- sinks

    def _emit(self, iteration: int, values: dict) -> None:
        if wandb.run is not None:
            wandb.log(values, step=iteration)

    def _append_jsonl(self, iteration: int, payload: dict) -> None:
        if not self.dump_jsonl:
            return
        job = getattr(getattr(self, "config", None), "job", None)
        if job is None:
            return
        path = os.path.join(job.path_local, self.jsonl_name)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a") as fp:
                fp.write(json.dumps({"iteration": iteration, **payload}) + "\n")
        except OSError as e:
            log.warning(f"Failed to append cross-view stats to {path}: {e}")
