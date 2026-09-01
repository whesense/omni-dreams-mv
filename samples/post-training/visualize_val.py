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

"""Visualize an E4 (student-init + static-recon, `causal_cosmos2_2B_single_
view_chunk2_t24_hdmap_static_recon_vae`) checkpoint on a validation split.

For each validation clip this renders two side-by-side comparison videos
using the SAME checkpoint, each panel labeled with a header and the row
captioned with the scene id + prompt:

  - ``sample_XXX_with_static.mp4``    = GT | HD-map | static-recon |
    generated (HD-map + static-recon)  (full conditioning, as trained)
  - ``sample_XXX_without_static.mp4`` = GT | HD-map | generated (HD-map only)
    (static-recon signal removed exactly the way training removed it)

The "without" variant zeroes the static-recon *post-VAE latent* after
encoding -- this is what the model's trained 20% dropout does
(``AbstractEmbModel.random_dropout_input`` multiplies the conditioner
tensor by 0; the hint ``PatchEmbed`` has ``bias=False``, so a zero latent
contributes exactly nothing). ``control_input_static_recon`` stays in
``model.preset_hint_keys`` so the per-rollout-chunk slicing in
``CausalJointCosmosModelHdmap.get_velocity_fn_from_batch`` still lines up;
only the tensor's *values* are zeroed, its shape is untouched. (An earlier
version fed a VAE-encoded black frame here -- a nonzero, out-of-distribution
signal the model never saw as "no static".)

This is a thin, sample-layer wrapper around the vendored
``omnidreams._src.omnidreams.inference.inference_mv.I2VInference`` -- the
existing standalone-checkpoint-inference reference implementation for this
model family -- extended with static-recon-aware preprocessing and the
paired with/without-static generation described above. Nothing under
post-training/ is modified.

Usage (from repo root, venv activated, PYTHONPATH set -- see
visualize_val.sh for a ready-to-run wrapper that does this for you):

    python samples/post-training/visualize_val.py \\
        --ckpt_path /path/to/checkpoints/iter_0008000/model \\
        --val_data_root /path/to/data/val

Only ``--ckpt_path`` and ``--val_data_root`` are required; everything else
has a release-matching default.
"""

from __future__ import annotations

import argparse
import os

import torch
from omnidreams._src.imaginaire.lazy_config import instantiate
from omnidreams._src.imaginaire.utils import distributed, log, misc
from omnidreams._src.imaginaire.utils.parallel_state_helper import is_tp_cp_pp_rank0
from omnidreams._src.imaginaire.visualize.video import save_img_or_video
from omnidreams._src.omnidreams.checkpointer.dcp import (
    DefaultLoadPlanner,
    DistributedCheckpointerS3Auto,
    ModelWrapper,
)
from omnidreams._src.omnidreams.checkpointer.dcp import (
    load as dcp_load,
)
from omnidreams._src.omnidreams.inference.inference_mv import (
    IS_PREPROCESSED_KEY,
    NUM_CONDITIONAL_FRAMES_KEY,
    I2VInference,
    prepare_multiview_data_batch,
    to_with_skip_tensor,
)
from omnidreams._src.omnidreams.utils.model_loader import load_model_from_checkpoint
from omnidreams._src.omnidreams.utils.panel_labels import label_and_stack_panels

HDMAP_KEY = "control_input_hdmap_bbox"
STATIC_KEY = "control_input_static_recon"

DEFAULT_EXPERIMENT = "causal_cosmos2_2B_single_view_chunk2_t24_hdmap_static_recon_vae"
DEFAULT_CONFIG_FILE = "omnidreams/_src/omnidreams/configs/causal_cosmos2/config.py"


def _clone_batch(data_batch: dict) -> dict:
    """Deep-enough clone so mutating one variant's tensors in place (VAE
    encoding overwrites hint keys in place) doesn't leak into the other."""
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in data_batch.items()}


def _normalize_pixel_key(data_batch: dict, key: str) -> None:
    if key not in data_batch:
        return
    data_batch[key] = data_batch[key].float()
    if not data_batch.get(IS_PREPROCESSED_KEY, False):
        data_batch[key] = data_batch[key] / 127.5 - 1.0
    data_batch[key] = torch.clamp(data_batch[key], -1, 1)


def _load_dcp_checkpoint(model, config, ckpt_path: str) -> None:
    """Load a DCP-format checkpoint *directory* (what scripts.train actually
    writes, e.g. ``.../checkpoints/iter_0006000/model``) directly.

    ``load_model_state_dict_from_checkpoint``
    (omnidreams/_src/omnidreams/utils/model_loader.py) hardcodes
    ``load_from_local = True`` for every local (non-``s3://``) path, which
    routes even DCP checkpoint directories through ``easy_io.load()`` --
    a loader for single-file formats (.pt/.json/...) that raises
    ``TypeError: Unsupported format`` on a directory with no extension. The
    correct DCP-directory loading code exists right below it in that same
    function but is unreachable because of the hardcode. This re-implements
    just that reachable path here in the sample layer (nothing under
    post-training/ is modified, per repo policy -- this bug should be
    reported upstream for re-vendoring).
    """
    ckpt_path = str(ckpt_path)
    if ckpt_path.startswith("s3://") and not ckpt_path.rstrip("/").endswith("/model"):
        full_path = os.path.join(ckpt_path, "model")
    else:
        full_path = ckpt_path

    checkpointer = DistributedCheckpointerS3Auto(
        config.checkpoint, config.job, callbacks=None, disable_async=True
    )
    model_wrapper = ModelWrapper(model)
    state_dict = model_wrapper.state_dict()
    storage_reader = checkpointer.get_storage_reader(full_path)
    dcp_load(
        state_dict,
        storage_reader=storage_reader,
        planner=DefaultLoadPlanner(allow_partial_load=True),
    )
    model_wrapper.load_state_dict(state_dict)
    torch.cuda.empty_cache()
    log.info(f"Loaded DCP checkpoint from {full_path}", rank0_only=True)


class StaticReconAblationInference(I2VInference):
    """I2VInference, extended to also render the same checkpoint's output
    with the static-recon hint held out, alongside the fully-conditioned
    (hdmap + static-recon) render, for direct comparison."""

    def __init__(
        self,
        experiment_name: str,
        ckpt_path: str,
        config_file: str = "omnidreams/_src/omnidreams/configs/causal_cosmos2/config.py",
        context_parallel_size: int = 1,
        guidance: float = 5.0,
        shift: float = 5.0,
        num_sampling_steps: int = 35,
        seed: int = 1,
    ):
        # Mirrors I2VInference.__init__, except the checkpoint load is done
        # via _load_dcp_checkpoint instead of letting load_model_from_
        # checkpoint attempt (and fail on) its broken local-DCP-directory
        # path -- see that function's docstring.
        self.experiment_name = experiment_name
        self.ckpt_path = ckpt_path
        self.config_file = config_file
        self.context_parallel_size = context_parallel_size
        self.guidance = guidance
        self.shift = shift
        self.num_sampling_steps = num_sampling_steps
        self.process_group = None

        if "RANK" in os.environ:
            self._init_distributed()

        misc.set_random_seed(seed=seed, by_rank=True)

        self.model, self.config = load_model_from_checkpoint(
            experiment_name=self.experiment_name,
            s3_checkpoint_dir=self.ckpt_path,
            config_file=self.config_file,
            load_ema_to_reg=False,
            instantiate_ema=False,
            cache_text_encoder=True,
            local_cache_dir=os.path.expanduser(
                os.getenv("IMAGINAIRE_CACHE_DIR", "~/.cache/imaginaire")
            ),
            skip_load_model=True,
        )
        _load_dcp_checkpoint(self.model, self.config, self.ckpt_path)

        # inplace_compute_text_embeddings_online (inference_mv.py) reads
        # self.model.neg_text_embeddings unconditionally, but that attribute
        # is only ever initialized (to None, in __init__) by the multiview
        # model classes (joint_causal_cosmos_mv_model.py and friends).
        # CausalJointCosmosModelHdmap -- the single-view model E4 actually
        # is -- never sets it, so the plain nn.Module attribute lookup
        # raises AttributeError. Match what those multiview __init__s do:
        # None means "no cached negative-prompt embedding yet", so it gets
        # computed online each call.
        if not hasattr(self.model, "neg_text_embeddings"):
            self.model.neg_text_embeddings = None

        try:
            for pos_embedder in self.model.net.pos_embedder_options.values():
                pos_embedder.reset_parameters()
            log.info("Reset pos_embedder parameters")
        except Exception as e:
            try:
                self.model.net.pos_embedder.reset_parameters()
                log.info("Reset pos_embedder parameters")
            except Exception as e2:
                log.warning(f"Error resetting pos_embedder parameters: {e2}")
            log.warning(f"Error resetting pos_embedder parameters: {e}")

        self.rank0 = True
        if self.context_parallel_size > 1:
            self.model.net.enable_context_parallel(self.process_group)
            self.rank0 = distributed.get_rank() == 0

        self.model.eval()
        self.model = self.model.to(dtype=torch.bfloat16)

        self.model.config.split_cp_in_model = False
        self.batch_size = 1
        self.generate_cnt = 0
        torch.cuda.empty_cache()

    def _preprocess_batch(self, data_batch: dict) -> dict:
        """Normalize video/hdmap/static-recon to [-1, 1], attach view
        bookkeeping, move to device/dtype, and compute text embeddings.
        Stops short of VAE-encoding the hints (unlike the parent's
        ``generate_from_batch``) so the caller can branch on that step.
        """
        _normalize_pixel_key(data_batch, "video")
        _normalize_pixel_key(data_batch, HDMAP_KEY)
        _normalize_pixel_key(data_batch, STATIC_KEY)
        data_batch[IS_PREPROCESSED_KEY] = True

        state_t = (
            self.model.config.state_t
            if hasattr(self.model.config, "state_t")
            else self.model.state_t
        )
        pixel_frames_per_view = int(self.model.tokenizer.get_pixel_num_frames(state_t))
        n_views = data_batch["video"].shape[2] // pixel_frames_per_view

        data_batch = prepare_multiview_data_batch(
            data_batch,
            n_views=n_views,
            num_video_frames_per_view=pixel_frames_per_view,
            device="cuda",
        )
        data_batch = to_with_skip_tensor(data_batch, **self.model.tensor_kwargs)
        self.inplace_compute_text_embeddings_online(data_batch)
        return data_batch

    def _run_variant(
        self,
        data_batch: dict,
        guidance: float,
        seed: int,
        num_steps: int,
        shift: float,
        use_negative_prompt: bool,
        zero_static_latent: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run get_data_and_condition + generation once. Both hint keys stay
        in ``model.preset_hint_keys`` and go through the normal VAE-encode +
        per-chunk-slice path. ``zero_static_latent`` zeroes the static-recon
        *latent* after encoding (see generate_pair) -- this reproduces the
        model's trained dropout exactly (random_dropout_input multiplies the
        conditioner tensor by 0; the hint PatchEmbed has bias=False, so a zero
        latent contributes nothing), unlike a VAE-encoded black frame.
        """
        self.clear_cache()
        raw_data, x0, _ = self.model.get_data_and_condition(data_batch)
        if zero_static_latent and STATIC_KEY in data_batch:
            data_batch[STATIC_KEY] = torch.zeros_like(data_batch[STATIC_KEY])
        with torch.no_grad():
            sample = self.model.generate_samples_from_batch(
                data_batch,
                guidance=guidance,
                shift=shift,
                state_shape=x0.shape[1:],
                n_sample=x0.shape[0],
                seed=seed,
                num_steps=num_steps,
                is_negative_prompt=use_negative_prompt,
                verbose=True,
            )
            video = self.model.decode(sample)
        return video.float().cpu(), raw_data.float().cpu()

    def generate_pair(
        self,
        raw_batch: dict,
        guidance: float,
        seed: int,
        num_steps: int,
        shift: float,
        use_negative_prompt: bool,
        num_conditional_frames: int,
    ) -> dict[str, torch.Tensor]:
        data_batch = dict(raw_batch)
        data_batch[NUM_CONDITIONAL_FRAMES_KEY] = num_conditional_frames
        prepared = self._preprocess_batch(data_batch)

        hdmap_viz = prepared[HDMAP_KEY].clone()
        static_viz = prepared[STATIC_KEY].clone()

        batch_with = _clone_batch(prepared)
        video_with, gt = self._run_variant(
            batch_with, guidance, seed, num_steps, shift, use_negative_prompt
        )

        # "Without" variant: zero the static-recon *latent* (post-VAE), which
        # is exactly what the model's trained 20% dropout does. Feeding a
        # VAE-encoded black frame instead would be a nonzero, OOD signal the
        # model never saw as "no static".
        batch_without = _clone_batch(prepared)
        video_without, _ = self._run_variant(
            batch_without, guidance, seed, num_steps, shift, use_negative_prompt,
            zero_static_latent=True,
        )

        return {
            "gt": gt,
            "hdmap": hdmap_viz.cpu(),
            "static_recon": static_viz.cpu(),
            "generated_with_static": video_with,
            "generated_without_static": video_without,
        }


def _save_panels(
    panels: list[torch.Tensor],
    labels: list[str],
    save_fp_wo_ext: str,
    fps: int,
    scene_caption: str = "",
    panel_width: int | None = None,
) -> None:
    """panels: list of [B, C, T, H, W] tensors in [-1, 1]; saved side by side
    with a header label above each panel and ``scene_caption`` under the row."""
    stacked = label_and_stack_panels(
        panels, labels, scene_caption=scene_caption, in01=False, panel_width=panel_width
    )
    save_img_or_video(stacked, save_fp_wo_ext, fps=fps)
    log.info(f"Saved {save_fp_wo_ext}.mp4", rank0_only=True)


def _scene_caption(batch: dict, sample_idx: int, args: argparse.Namespace) -> str:
    key_list = batch.get("__key__") or []
    key = key_list[0] if key_list else "?"
    cap_raw = batch.get("ai_caption", [[""]])
    cap_raw = cap_raw[0] if cap_raw else ""
    cap_txt = cap_raw[0] if isinstance(cap_raw, (list, tuple)) and cap_raw else str(cap_raw)
    return (
        f"sample {sample_idx:03d} · scene {key} · cfg={args.guidance} "
        f"steps={args.num_steps} cond-frames={args.num_conditional_frames}  |  {cap_txt}"
    ).strip()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize an E4 static-recon checkpoint on a validation split"
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        required=True,
        help="Path to the E4 checkpoint (local DCP dir or s3://...)",
    )
    parser.add_argument(
        "--val_data_root",
        type=str,
        required=True,
        help="Validation data root (data/{video,hdmap,static_recon,caption}/...)",
    )
    parser.add_argument(
        "--experiment", type=str, default=DEFAULT_EXPERIMENT, help="Experiment config name"
    )
    parser.add_argument(
        "--config_file", type=str, default=DEFAULT_CONFIG_FILE, help="Path to configuration file"
    )
    parser.add_argument(
        "--context_parallel_size", type=int, default=1, help="Context parallel size"
    )
    parser.add_argument(
        "--guidance", type=float, default=5.0, help="Classifier-free guidance scale"
    )
    parser.add_argument("--shift", type=float, default=5.0, help="Diffusion shift parameter")
    parser.add_argument("--num_steps", type=int, default=35, help="Number of sampling steps")
    parser.add_argument("--seed", type=int, default=1, help="Random seed")
    parser.add_argument(
        "--num_conditional_frames", type=int, default=1, help="Number of I2V conditional frames"
    )
    parser.add_argument(
        "--use_negative_prompt", action="store_true", default=False, help="Use negative prompt CFG"
    )
    parser.add_argument("--fps", type=int, default=10, help="Output video fps")
    parser.add_argument(
        "--panel_width",
        type=int,
        default=None,
        help="Resize each panel to this width in the stacked strip (aspect-preserving); "
        "keeps a wide multi-panel row under the H.264 max frame width. Default: native.",
    )
    parser.add_argument(
        "--num_samples", type=int, default=5, help="Number of validation clips to visualize"
    )
    parser.add_argument(
        "--save_root", type=str, default="results/e4_static_recon_val", help="Output directory"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    os.environ.setdefault("NVTE_FUSED_ATTN", "0")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_grad_enabled(False)

    # Resolve to an absolute path up front and log it below -- visualize_val.sh
    # cd's into post-training/ before invoking this script, so a relative
    # --save_root (the default) lands under post-training/results/..., not
    # the repo root. Printing the resolved path avoids "it ran but I can't
    # find the videos" confusion.
    args.save_root = os.path.abspath(args.save_root)
    os.makedirs(args.save_root, exist_ok=True)
    log.info(f"Videos will be saved under: {args.save_root}", rank0_only=True)

    engine = StaticReconAblationInference(
        experiment_name=args.experiment,
        ckpt_path=args.ckpt_path,
        config_file=args.config_file,
        context_parallel_size=args.context_parallel_size,
        guidance=args.guidance,
        shift=args.shift,
        num_sampling_steps=args.num_steps,
        seed=args.seed,
    )

    # Bypass the frozen loaded config: instantiate the val dataloader
    # directly with the user-supplied data_root (and val_holdout_frac=1.0 so
    # the whole directory counts as val, matching launch_av2_mpi.sh's
    # external-val-split convention -- not just the trailing 5% holdout).
    dataloader = instantiate(
        engine.config.dataloader_val,
        is_train=False,
        num_workers=0,
        data_root=args.val_data_root,
        val_holdout_frac=1.0,
    )

    for i, batch in enumerate(dataloader):
        if i >= args.num_samples:
            break
        key_list = batch.get("__key__") or []
        scene = str(key_list[0]) if key_list else "unknown"
        scene_slug = "".join(c if (c.isalnum() or c in "-_") else "_" for c in scene)[:40]
        with_path = os.path.join(args.save_root, f"sample_{i:03d}_{scene_slug}_with_static")
        without_path = os.path.join(args.save_root, f"sample_{i:03d}_{scene_slug}_without_static")
        if os.path.exists(with_path + ".mp4") and os.path.exists(without_path + ".mp4"):
            log.info(f"Skipping sample {i}, already exists", rank0_only=True)
            continue

        scene_caption = _scene_caption(batch, i, args)
        log.info(f"[{i}] {scene_caption}", rank0_only=True)
        with open(os.path.join(args.save_root, "scenes.tsv"), "a", encoding="utf-8") as _mf:
            _prompt = scene_caption.split("  |  ", 1)[-1].replace("\t", " ").replace("\n", " ")
            _mf.write(f"{i}\t{scene}\tsample_{i:03d}_{scene_slug}_with_static.mp4\t{_prompt}\n")

        out = engine.generate_pair(
            batch,
            guidance=args.guidance,
            seed=args.seed,
            num_steps=args.num_steps,
            shift=args.shift,
            use_negative_prompt=args.use_negative_prompt,
            num_conditional_frames=args.num_conditional_frames,
        )

        if args.context_parallel_size > 1 and not is_tp_cp_pp_rank0():
            continue

        _save_panels(
            [out["gt"], out["hdmap"], out["static_recon"], out["generated_with_static"]],
            ["GT", "HD-map", "static-recon", "generated (HD-map + static-recon)"],
            with_path,
            fps=args.fps,
            scene_caption=scene_caption,
            panel_width=args.panel_width,
        )
        _save_panels(
            [out["gt"], out["hdmap"], out["generated_without_static"]],
            ["GT", "HD-map", "generated (HD-map only)"],
            without_path,
            fps=args.fps,
            scene_caption=scene_caption,
            panel_width=args.panel_width,
        )

    engine.cleanup()


if __name__ == "__main__":
    main()
