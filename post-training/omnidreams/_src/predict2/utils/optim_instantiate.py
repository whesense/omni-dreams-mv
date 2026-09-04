# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.


import hydra
import torch
from omegaconf import ListConfig
from torch import nn

from omnidreams._src.imaginaire.utils import log
from omnidreams._src.predict2.utils.fused_adam_dtensor import FusedAdam


# Substrings identifying freshly-added, zero-initialised hint branches (e.g.
# `additional_hint_patch_embeddings.control_input_static_recon`). A branch that starts at
# exactly zero has to climb to its natural weight scale (~1/sqrt(fan_in)) before it
# contributes anything, and AdamW's normalised step means that climb happens at roughly
# `lr` per iteration regardless of gradient magnitude — thousands of same-signed steps at
# the backbone's fine-tuning lr. `hint_lr_multiplier` gives those branches their own,
# faster group so a short run can actually train them. See get_base_optimizer.
DEFAULT_HINT_PARAM_SUBSTRINGS: tuple[str, ...] = ("additional_hint_patch_embeddings",)


def get_regular_param_group(net: nn.Module, exclude_substrings: tuple[str, ...] = ()):
    """
    seperate the parameters of the network into two groups: decay and no_decay.
    based on nano_gpt codebase.

    `exclude_substrings` drops parameters whose qualified name contains any of them, so a
    caller can pull them out into a separate param group instead (see get_base_optimizer).
    """
    param_dict = {pn: p for pn, p in net.named_parameters()}
    param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
    if exclude_substrings:
        param_dict = {
            pn: p for pn, p in param_dict.items() if not any(s in pn for s in exclude_substrings)
        }

    decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
    nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
    return decay_params, nodecay_params


def get_hint_param_group(net: nn.Module, substrings: tuple[str, ...]) -> list[torch.nn.Parameter]:
    """Trainable parameters whose qualified name contains any of `substrings`."""
    return [p for pn, p in net.named_parameters() if p.requires_grad and any(s in pn for s in substrings)]


def get_base_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    optim_type: str = "adamw",
    hint_lr_multiplier: float = 1.0,
    hint_param_substrings: tuple[str, ...] = DEFAULT_HINT_PARAM_SUBSTRINGS,
    **kwargs,
) -> torch.optim.Optimizer:
    # At the 1.0 default nothing is split out, so the optimizer stays a single group and
    # every existing experiment keeps its exact previous behaviour.
    split_hint = hint_lr_multiplier != 1.0
    hint_substrings = tuple(hint_param_substrings) if split_hint else ()
    net_decay_param, net_nodecay_param = get_regular_param_group(model, exclude_substrings=hint_substrings)

    num_decay_params = sum(p.numel() for p in net_decay_param)
    num_nodecay_params = sum(p.numel() for p in net_nodecay_param)
    net_param_total = num_decay_params + num_nodecay_params
    log.critical(f"total num parameters : {net_param_total:,}")


    param_group = [
        {
            "params": net_decay_param + net_nodecay_param,
            "lr": lr,
            "weight_decay": weight_decay,
        },
    ]

    if split_hint:
        hint_params = get_hint_param_group(model, hint_substrings)
        if not hint_params:
            raise ValueError(
                f"hint_lr_multiplier={hint_lr_multiplier} was requested but no trainable parameter "
                f"name contains any of {hint_substrings}. Failing loudly rather than silently "
                "training the hint branch at the backbone lr — check the net actually builds the "
                "branch (net.hint_channels) and that the substrings match its module name."
            )
        # Same weight_decay as the rest of the net: this group exists to change the
        # branch's *learning rate*, and nothing about a zero-init branch justifies
        # exempting it from the regularisation everything else gets. Decoupled decay
        # shrinks by (1 - lr*wd) per step, which at any sane wd is orders of magnitude
        # under the ~lr gradient step, so it does not meaningfully slow the branch's
        # climb out of zero either — the reason to skip it was never real.
        param_group.append(
            {
                "params": hint_params,
                "lr": lr * hint_lr_multiplier,
                "weight_decay": weight_decay,
            }
        )
        log.critical(
            f"hint param group: {sum(p.numel() for p in hint_params):,} params at "
            f"lr={lr * hint_lr_multiplier:g} (x{hint_lr_multiplier:g}), weight_decay={weight_decay:g}"
        )

    if optim_type == "adamw":
        opt_cls = torch.optim.AdamW
    elif optim_type == "fusedadam":
        opt_cls = FusedAdam
    else:
        raise ValueError(f"Unknown optimizer type: {optim_type}")

    for k, v in kwargs.items():
        if isinstance(v, ListConfig):
            kwargs[k] = list(v)

    return opt_cls(param_group, **kwargs)


def get_base_scheduler(
    optimizer: torch.optim.Optimizer,
    model: nn.Module,
    scheduler_config: dict,
):
    net_scheduler = hydra.utils.instantiate(scheduler_config)
    net_scheduler.model = model

    # One lambda per param group: LambdaLR asserts len(lr_lambda) == len(param_groups),
    # and get_base_optimizer above emits a second group when hint_lr_multiplier != 1.0.
    # Every group follows the same schedule shape — LambdaLR scales each group's own
    # `initial_lr`, so the hint group keeps its multiplier through the whole schedule.
    #
    # Note this function is currently unused: every model in this tree imports
    # `get_base_scheduler` from imaginaire/utils/optim_instantiate.py, which already
    # handled N param groups. The hint group works because of *that* copy, not this one.
    # Kept in sync so the two don't diverge if a caller ever switches over.
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=[net_scheduler.schedule] * len(optimizer.param_groups),
    )
