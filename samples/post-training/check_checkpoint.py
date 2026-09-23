#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compare a checkpoint's network weights against the experiment config that will load it.

The DCP loader runs with ``allow_partial_load=True``, so a key the config expects but
the checkpoint does not carry is loaded silently and that module keeps its freshly
initialized weights. This script reports those keys instead.

Usage (from the repo root, with the venv built by setup_env.sh)::

    post-training/.venv/bin/python samples/post-training/check_checkpoint.py \
        /abs/path/to/checkpoints/iter_000010000 [hydra-overrides...]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

_RELEASE_DIR = Path(__file__).resolve().parents[2] / "post-training"
sys.path[:0] = [
    str(_RELEASE_DIR),
    str(_RELEASE_DIR / "packages" / "cosmos-cuda"),
    str(_RELEASE_DIR / "packages" / "cosmos-oss"),
]

DEFAULT_EXPERIMENT = "teacher_cosmos2_2B_single_view_t24_hdmap_static_recon_vae"
DEFAULT_CONFIG_FILE = "omnidreams/_src/omnidreams/configs/causal_cosmos2/config.py"
NET_PREFIX = "net."


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    argv = sys.argv[1:]
    overrides: list[str] = []
    if "--" in argv:
        split_at = argv.index("--")
        argv, overrides = argv[:split_at], argv[split_at + 1 :]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", help="DCP checkpoint directory (iter_XXXXXXXXX) or consolidated .pt"
    )
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--config_file", default=DEFAULT_CONFIG_FILE)
    return parser.parse_args(argv), overrides


def checkpoint_net_keys(checkpoint: Path) -> set[str]:
    """Network parameter names held by the checkpoint, without the `net.` prefix."""
    if checkpoint.is_dir():
        from torch.distributed.checkpoint import FileSystemReader

        model_dir = checkpoint / "model" if (checkpoint / "model").is_dir() else checkpoint
        keys = FileSystemReader(model_dir).read_metadata().state_dict_metadata.keys()
    else:
        state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
        state = state.get("model", state)
        keys = state.keys()
    return {k[len(NET_PREFIX) :] for k in keys if k.startswith(NET_PREFIX)}


def config_net_keys(experiment: str, config_file: str, overrides: list[str]) -> set[str]:
    """Network parameter names the experiment config builds, without instantiating weights."""
    import importlib

    from omnidreams._src.imaginaire.lazy_config import instantiate
    from omnidreams._src.imaginaire.utils.config_helper import get_config_module, override

    config = importlib.import_module(get_config_module(config_file)).make_config()
    config = override(config, ["--", f"experiment={experiment}"] + overrides)
    with torch.device("meta"):
        net = instantiate(config.model.config.net)
    return set(net.state_dict().keys())


def main() -> int:
    args, overrides = parse_args()
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.exists():
        print(f"ERROR: no such checkpoint: {checkpoint}", file=sys.stderr)
        return 2

    # The config file is addressed relative to the release tree, as scripts.train does.
    os.chdir(_RELEASE_DIR)

    ckpt_keys = checkpoint_net_keys(checkpoint)
    config_keys = config_net_keys(args.experiment, args.config_file, overrides)

    missing = sorted(config_keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - config_keys)

    print(f"checkpoint: {checkpoint}")
    print(f"experiment: {args.experiment}")
    print(f"net keys: {len(ckpt_keys)} in checkpoint, {len(config_keys)} in config")
    for branch in ("additional_patch_embedding", "additional_hint_patch_embeddings"):
        in_ckpt = sum(1 for k in ckpt_keys if k.startswith(branch))
        in_config = sum(1 for k in config_keys if k.startswith(branch))
        print(f"  {branch}: {in_ckpt} in checkpoint, {in_config} in config")

    for label, keys in (
        ("missing from checkpoint", missing),
        ("unexpected in checkpoint", unexpected),
    ):
        if keys:
            print(f"\n{len(keys)} keys {label}:")
            for key in keys[:20]:
                print(f"  {key}")
            if len(keys) > 20:
                print(f"  ... and {len(keys) - 20} more")

    if missing or unexpected:
        return 1
    print("\nOK: every network key matches.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
