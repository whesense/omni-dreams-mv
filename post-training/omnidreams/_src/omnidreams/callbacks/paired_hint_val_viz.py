# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""In-training validation callback: labeled GT / HD-map / static-recon /
generated comparison videos, swept over the static-recon hint's strength.

Once per selected validation round it renders the first ``num_samples`` clips of
a curated scene set (``scenes_data_root``, defaulting to the run's val data
root), running the *live* model's own generation once per value of
``sweep_values`` and stacking
GT | HD-map | static-recon | without static hint | with static hint into one captioned
strip (see ``panel_labels.label_and_stack_panels``), written to
``{job.path_local}/PairedHintValViz/`` (and Weights & Biases when online). Same layout
as ``run_jobs/infer_e5_scale.sh`` against a finished checkpoint.

The default sweep is ``[0, 1]``: scale 0 is exactly "without static-recon" (the hint
``PatchEmbed`` is bias-free, so a zeroed contribution is indistinguishable from the
zeroed latent the model saw under its static dropout), scale 1 is the trained model.
Pass more values (e.g. ``[0, 1, 2, 3]``) for a strength sweep; those panels are
labelled ``static xN``.

Design notes:
  * Runs in ``on_validation_end`` (once per round), NOT per val step: the
    trainer's val loader is ``DistributedSampler``-sharded, so different DP
    groups see different clips — filtering/branching on that would desync the
    CP/FSDP collectives inside ``generate_samples_from_batch`` and deadlock.
    This callback builds its own *un-sharded* loader instead, so every rank
    generates the same clips in lockstep; only global rank-0 writes a file.
  * Fully wrapped in try/except + RNG snapshot/restore, so a viz failure can
    never interrupt or perturb training.
  * Generation is expensive — keep ``num_samples`` small.

Curating which scenes get drawn:
  * ``scene_indices=[0, 5]`` — render exactly those entries of the sorted-uuid
    val set (take the numbers from ``run_infer_e5.py``'s ``scenes.tsv``).
  * else ``num_samples`` — the first N.
  * ``scenes_data_root`` — optionally draw from a directory with the same
    ``{video,hdmap,static_recon,caption}/<camera>/<uuid>.*`` layout containing
    only the scenes you want (symlinks fine); indices/N then apply to it.
"""

from __future__ import annotations

import contextlib
import os
import random

import numpy as np
import torch

from omnidreams._src.imaginaire.lazy_config import instantiate
from omnidreams._src.imaginaire.model import ImaginaireModel
from omnidreams._src.imaginaire.utils import distributed, log, misc
from omnidreams._src.imaginaire.utils.callback import Callback
from omnidreams._src.imaginaire.visualize.video import save_img_or_video
from omnidreams._src.omnidreams.utils.hint_scale import hint_scale
from omnidreams._src.omnidreams.utils.panel_labels import label_and_stack_panels
from omnidreams._src.predict2_multiview.datasets.multiview import collate_fn

HDMAP_KEY = "control_input_hdmap_bbox"
STATIC_KEY = "control_input_static_recon"
NUM_CONDITIONAL_FRAMES_KEY = "num_conditional_frames"


@contextlib.contextmanager
def _preserved_rng():
    """generate_samples_from_batch calls misc.set_random_seed(); snapshot and
    restore every global RNG so training data order / dropout stay unperturbed."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


@contextlib.contextmanager
def _pinned_hint_dropout(model: ImaginaireModel):
    """Pin the hint embedders' dropout to 0.0 so the sweep's only variable is the scale.

    As of today this is belt-and-braces: generation goes through
    ``get_velocity_fn_from_batch`` -> ``get_condition_uncondition``, which already
    overrides the *conditional* branch to ``conditional_dropout_rate(embedder)`` —
    0.0 for any rate below 1.0 — so the hint is never randomly dropped from the panel
    that is actually rendered. (The uncond branch keeps its 1.0 override; that is the
    CFG delta and is meant to be there.)

    It is pinned here anyway because that invariant lives in another module and fails
    silently in the one direction that matters: raise ``control_input_static_recon``'s
    dropout_rate to 1.0 and ``conditional_dropout_rate`` starts returning 1.0, which
    zeroes the hint in *every* panel. The row would then look exactly like a branch
    that learned nothing — indistinguishable, on the video, from a genuinely failed
    experiment. One local pin is cheaper than that ambiguity.

    Text is deliberately left alone: its 1.0 is the trained regime, not an accident.
    """
    embedders = getattr(getattr(model, "conditioner", None), "embedders", None)
    if embedders is None:
        yield
        return
    pinned = {key: embedders[key] for key in (HDMAP_KEY, STATIC_KEY) if key in embedders}
    previous = {key: emb.dropout_rate for key, emb in pinned.items()}
    for emb in pinned.values():
        emb.dropout_rate = 0.0
    try:
        yield
    finally:
        for key, emb in pinned.items():
            emb.dropout_rate = previous[key]


@contextlib.contextmanager
def _cp_disabled_for_unsplit_generation(model: ImaginaireModel):
    """Run generation with context parallelism off when the net expects pre-split input.

    generate_samples_from_batch (joint_causal_cosmos_model.py) always keeps its
    sampling-loop noise state *full length* on every CP rank ("CP broadcast (no
    split; net handles CP split internally)"), and CausalJointCosmosModelHdmap's
    velocity_fn keeps the condition/hint tensors full length to match. Two
    families of nets sit behind that convention:

      * causal/chunked (E1/E4, ``cosmos_v2_2b_causal_hdmap`` ->
        CosmosCausalHdmapDiT, split_cp_in_model=False): really does split
        internally (split_inputs_cp / cat_outputs_cp in causal_cosmos.py), so
        full-length in / full-length out is correct. Leave CP alone.
      * bidirectional full-block (E2/E5, ``cosmos_v1_2B_hdmap`` ->
        MinimalV1LVGDiTHdmapConcat, split_cp_in_model=True): a plain MiniTrainDIT,
        which assumes its input is *already* CP-split — only VideoPositionEmb
        scales T back up by cp_size to build rope, then splits the embedding.
        Feeding it the full T=state_t block with CP enabled therefore asks for
        rope over state_t * cp_size latent frames, which overruns the rope
        buffer (max_frames=128; e.g. 24 * 8 = 192 -> "Sizes of tensors must
        match except in dimension 3. Expected size 128 but got size 192").

    For the second family the whole block has to be denoised on one GPU, exactly
    like the validated single-clip inference path (run_jobs/infer_e5.sh runs E5
    at context_parallel_size=1). Every rank generates the same clip anyway (this
    callback deliberately uses an un-sharded loader), so dropping CP costs
    redundant compute, not correctness, and removes CP collectives rather than
    desyncing them.

    max_latent_frames_per_gpu is pinned to 1 for the same window: it only sizes
    the causal KV cache (_initialize_kv_cache), which cp_size no longer divides,
    so it would otherwise allocate frame_seq_length * state_t tokens of k+v per
    block on a single rank — ~19 GB at 704x1280/t24/28 blocks, on top of live
    training state — for a cache this net never reads (MinimalV1LVGDiTHdmapConcat.
    forward drops kv_cache with the rest of **kwargs, and a full-block model
    denoises in one pass anyway).

    Shadowing get_context_parallel_group (a staticmethod) with an instance
    attribute is what keeps broadcast_split_for_model_parallelsim — called
    *inside* generate_samples_from_batch, after this callback has handed off —
    from re-enabling CP on the net.
    """
    cp_group = model.get_context_parallel_group()
    if not getattr(model.config, "split_cp_in_model", False) or cp_group is None or cp_group.size() <= 1:
        yield
        return
    was_enabled = getattr(model.net, "is_context_parallel_enabled", False)
    max_latent_frames = model.max_latent_frames_per_gpu
    model.net.disable_context_parallel()
    model.get_context_parallel_group = lambda: None
    model.max_latent_frames_per_gpu = 1
    try:
        yield
    finally:
        del model.get_context_parallel_group
        model.max_latent_frames_per_gpu = max_latent_frames
        if was_enabled:
            model.net.enable_context_parallel(cp_group)


def _slug(s: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_") else "_" for c in s)[:40]


class PairedHintValViz(Callback):
    def __init__(
        self,
        enabled: bool = True,
        every_n_validation: int = 1,
        num_samples: int = 1,
        num_steps: int = 20,
        guidance: float = 5.0,
        shift: float = 5.0,
        seed: int = 1,
        num_conditional_frames: int = 1,
        fps: int = 10,
        panel_width: int = 640,
        sweep_axis: str = "static_scale",
        sweep_values: list[float] | None = None,
        scenes_data_root: str | None = None,
        scene_indices: list[int] | None = None,
        show_prompt: bool = False,
        save_dir: str = "PairedHintValViz",
    ):
        self.enabled = enabled
        self.every_n_validation = max(1, every_n_validation)
        self.num_samples = num_samples
        # explicit indices into the (sorted-uuid) val set — e.g. [0, 5]; wins
        # over num_samples when set.
        self.scene_indices = sorted({int(i) for i in scene_indices}) if scene_indices else None
        self.num_steps = num_steps
        self.guidance = guidance
        self.shift = shift
        self.seed = seed
        self.num_conditional_frames = num_conditional_frames
        self.fps = fps
        self.panel_width = panel_width
        # "static_scale": vary the hint branch's contribution at the input (hint_scales).
        # "guidance": vary the CFG extrapolation of the output instead. They probe
        # different things and must not be varied together, or the row means nothing —
        # whichever axis is swept, the other stays pinned at its configured value.
        if sweep_axis not in ("static_scale", "guidance"):
            raise ValueError(f"sweep_axis must be 'static_scale' or 'guidance', got {sweep_axis!r}")
        self.sweep_axis = sweep_axis
        # 0 = without static hint, 1 = with. Keep both in any longer sweep: they are the
        # reference the rest of the row is read against.
        self.sweep_values = [float(v) for v in (sweep_values if sweep_values else [0.0, 1.0])]
        self.scenes_data_root = scenes_data_root
        # Off by default, matching infer_i2v.py's --show_prompt: the caption is long and
        # clutters the strip, and under a text-free recipe (text.dropout_rate=1.0) it is
        # worse than clutter — it puts a prompt on screen that never entered the forward
        # pass. The scene id in the caption bar is what identifies the clip; the prompt
        # itself stays in the log line and in run_infer_e5.py's scenes.tsv.
        self.show_prompt = show_prompt
        self.save_dir = save_dir

        self._validation_round = -1
        self._local_dir: str | None = None
        self._loader = None

    # ------------------------------------------------------------------ setup
    def on_train_start(self, model: ImaginaireModel, iteration: int = 0) -> None:
        if not self.enabled:
            return
        self._local_dir = os.path.join(self.config.job.path_local, self.save_dir)
        if distributed.get_rank() == 0:
            os.makedirs(self._local_dir, exist_ok=True)
            log.info(f"PairedHintValViz: writing to {self._local_dir}")

    def on_validation_start(self, model, dataloader_val, iteration: int = 0) -> None:
        self._validation_round += 1

    # --------------------------------------------------------------- main hook
    @torch.no_grad()
    def on_validation_end(self, model: ImaginaireModel, iteration: int = 0) -> None:
        if not self.enabled or self._validation_round % self.every_n_validation != 0:
            return
        try:
            with _preserved_rng(), _cp_disabled_for_unsplit_generation(model):
                self._run(model, iteration)
        except Exception as e:  # never break training over a viz failure
            log.exception(f"PairedHintValViz: iter {iteration} failed: {e!r}")
        finally:
            model.kv_cache1 = None
            model.kv_cache2 = None
            torch.cuda.empty_cache()

    def _get_loader(self):
        """Own, *un-sharded* val loader — every rank iterates the same clips so
        generate_samples_from_batch's collectives stay in lockstep."""
        if self._loader is not None:
            return self._loader
        kw = dict(is_train=False, num_workers=0, val_holdout_frac=1.0)
        if self.scenes_data_root:
            kw["data_root"] = self.scenes_data_root
        sharded = instantiate(self.config.dataloader_val, **kw)
        # collate_fn=collate_fn: reuse the dataset's own collate (groups
        # non-tensor fields into plain lists, tensors via torch.stack) rather
        # than torch's default_collate, which raises TypeError the moment any
        # field is None — e.g. front_cam_view_idx_sample_position is always
        # None for single-camera configs (LocalMultiviewVideoDataset.__getitem__),
        # which every other consumer of this dataset tolerates via this same
        # collate_fn.
        self._loader = torch.utils.data.DataLoader(
            sharded.dataset, batch_size=1, shuffle=False, sampler=None, num_workers=0, collate_fn=collate_fn
        )
        return self._loader

    def _run(self, model: ImaginaireModel, iteration: int) -> None:
        loader = self._get_loader()
        if self.scene_indices:
            # Index the dataset directly and collate only the wanted samples,
            # rather than iterating `loader` up to max(scene_indices) (which
            # would eagerly collate every skipped index in between too).
            dataset = loader.dataset
            wanted = self.scene_indices
            rendered = 0
            for i in wanted:
                if i >= len(dataset):
                    continue
                batch = collate_fn([dataset[i]])
                self._render_sample(model, misc.to(batch, device="cuda"), iteration, i)
                rendered += 1
            if rendered < len(wanted):
                log.warning(
                    f"PairedHintValViz: scene_indices={wanted} but val set only had {rendered} of them"
                )
            return
        for n, batch in enumerate(loader):
            if n >= self.num_samples:
                break
            self._render_sample(model, misc.to(batch, device="cuda"), iteration, n)

    # ------------------------------------------------------------- generation
    def _prepare(self, model: ImaginaireModel, raw: dict) -> dict:
        """Clone the raw val batch and attach text embeddings — nothing else.

        Video / hint normalization (uint8 -> [-1, 1]) and VAE encoding are left
        to ``model.get_data_and_condition`` so they run byte-for-byte the same
        ops, in the same order, as ``training_step`` / ``validation_step``.
        """
        data_batch = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in raw.items()}
        data_batch[NUM_CONDITIONAL_FRAMES_KEY] = self.num_conditional_frames
        if (
            model.config.text_encoder_config is not None
            and model.config.text_encoder_config.compute_online
        ):
            model.inplace_compute_text_embeddings_online(data_batch)
        return data_batch

    @staticmethod
    def _pixel_panel(raw: dict, key: str) -> torch.Tensor:
        """uint8 [0,255] hint clip -> [-1, 1] float, for display only (never
        fed to the model — the model gets the raw uint8 and normalizes itself)."""
        return (raw[key].detach().float() / 127.5 - 1.0).clamp(-1.0, 1.0).cpu()

    def _generate(
        self, model: ImaginaireModel, data_batch: dict, guidance: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        model.kv_cache1 = None
        model.kv_cache2 = None
        raw_data, x0, _ = model.get_data_and_condition(data_batch)
        sample = model.generate_samples_from_batch(
            data_batch,
            guidance=self.guidance if guidance is None else guidance,
            shift=self.shift,
            state_shape=x0.shape[1:],
            n_sample=x0.shape[0],
            seed=self.seed,
            num_steps=self.num_steps,
            is_negative_prompt=False,
            verbose=False,
        )
        return model.decode(sample).float().cpu(), raw_data.float().cpu()

    def _render_sample(self, model: ImaginaireModel, raw: dict, iteration: int, sample_idx: int) -> None:
        prepared = self._prepare(model, raw)
        hdmap_viz = self._pixel_panel(raw, HDMAP_KEY)
        static_viz = self._pixel_panel(raw, STATIC_KEY)

        key_list = raw.get("__key__") or []
        scene = str(key_list[0]) if key_list else "unknown"
        cap = raw.get("ai_caption", [[""]])
        cap = cap[0] if cap else ""
        cap = cap[0] if isinstance(cap, (list, tuple)) and cap else str(cap)
        # The swept quantity lives in the per-panel labels; the caption carries only the
        # settings held fixed across the row, so `cfg=` would be a lie when it is the
        # thing being swept. The default without/with static pair needs no sweep tag.
        pinned = "" if self.sweep_axis == "guidance" else f"cfg={self.guidance} "
        sweep_part = ""
        if self.sweep_axis == "guidance" or self.sweep_values != [0.0, 1.0]:
            sweep = ",".join(f"{v:g}" for v in self.sweep_values)
            sweep_part = f" · {self.sweep_axis} sweep={sweep}"
        prompt_part = f"  |  {cap}" if self.show_prompt else ""
        caption = (
            f"iter {iteration} · scene {scene} · {pinned}"
            f"steps={self.num_steps} cond-frames={self.num_conditional_frames}"
            f"{sweep_part}{prompt_part}"
        ).strip()
        log.info(f"PairedHintValViz: iter {iteration} sample {sample_idx} scene={scene} prompt={cap[:100]!r}")
        scene_slug = _slug(scene)

        # Same seed / steps / inputs for every panel, so the only thing that varies across
        # the row is how loudly the static-recon hint is injected (or amplified). The
        # batch is re-cloned per panel because get_data_and_condition VAE-encodes the
        # hints in place and generation mutates what it is handed.
        panels, labels, gt = [], [], None
        with _pinned_hint_dropout(model):
            for value in self.sweep_values:
                batch = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in prepared.items()}
                if self.sweep_axis == "guidance":
                    video, gt = self._generate(model, batch, guidance=value)
                    labels.append(f"generated (cfg {value:g})")
                else:
                    with hint_scale(model, value, STATIC_KEY):
                        video, gt = self._generate(model, batch)
                    # x0 is exactly the trained static-free mode: the hint PatchEmbed is
                    # bias-free, so a zeroed contribution is indistinguishable from the
                    # zeroed latent the model saw under its static dropout.
                    # Same labels as infer_i2v.py's compare strip.
                    if value == 0:
                        labels.append("without static hint")
                    elif value == 1:
                        labels.append("with static hint")
                    else:
                        labels.append(f"static x{value:g}")
                panels.append(video)

        self._save(
            [gt, hdmap_viz, static_viz, *panels],
            ["GT", "HD-map", "static-recon", *labels],
            caption,
            iteration,
            sample_idx,
            scene_slug,
            f"{self.sweep_axis}_sweep",
        )

    def _save(self, panels, labels, caption, iteration, sample_idx, scene_slug, variant) -> None:
        # Global rank-0 only. Every other rank generated its own (identical)
        # clip for collective symmetry, then discards it here.
        if distributed.get_rank() != 0:
            return
        stacked = label_and_stack_panels(
            panels, labels, scene_caption=caption, in01=False, panel_width=self.panel_width
        )
        os.makedirs(self._local_dir, exist_ok=True)
        base = os.path.join(
            self._local_dir, f"iter_{iteration:09d}_s{sample_idx:02d}_{scene_slug}_{variant}"
        )
        save_img_or_video(stacked, base, fps=self.fps)
        log.info(f"PairedHintValViz: saved {base}.mp4")

        if getattr(self.config.job, "wandb_mode", "disabled") == "online":
            try:
                import wandb

                if wandb.run is not None:
                    clip = (stacked.clamp(0, 1) * 255).to(torch.uint8).permute(1, 0, 2, 3).numpy()
                    wandb.log(
                        {f"val_viz/{variant}_{scene_slug}": wandb.Video(clip, fps=self.fps, format="mp4")},
                        step=iteration,
                    )
            except Exception as e:
                log.warning(f"PairedHintValViz: wandb log failed: {e!r}")
