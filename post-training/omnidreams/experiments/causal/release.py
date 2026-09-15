# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from hydra.core.config_store import ConfigStore

from omnidreams._src.omnidreams.configs.causal_cosmos2.defaults.dataloader import (
    DEFAULT_STATIC_RECON_KEY_MAPPING,
)
from omnidreams.checkpoints_omnidreams import (
    S3_URI_L1B_TEACHER,
    S3_URI_L2A_STUDENT_INIT,
    register_checkpoints,
)

# Chains predict2's registry first, then registers the omnidreams SV
# ancestry checkpoints (L0 distilled, L1b teacher, L2a student-init).
# `cosmos-oss/scripts/train.py` calls `download_checkpoint(load_path)` on these
# s3 URIs and resolves them via `CheckpointConfig.hf` to the local HF cache path
# (pre-staged offline by `ckpt_ancestry/link_hf_cache.sh`). Once the weights are
# actually published, only `_HF_REVISION` in `checkpoints_omnidreams.py`
# needs to change — these configs stay as-is.
register_checkpoints()


from omnidreams._src.imaginaire.lazy_config import LazyDict

# In-training validation viz: labeled GT | HD-map | static-recon | generated
# comparison clips (impl: omnidreams/_src/omnidreams/callbacks/paired_hint_val_viz.py).
# Referenced by _target_ string so this module stays free of heavy imports; the
# class is resolved when the trainer builds its callbacks. Generation is costly.
# Common CLI overrides:
#   trainer.callbacks.paired_hint_val_viz.enabled=false          # turn off
#   trainer.callbacks.paired_hint_val_viz.scene_indices=[0,5]    # draw exactly
#       # these entries of the (sorted-uuid) val set — pick from run_infer_e5.py's
#       # scenes.tsv `idx` column; wins over num_samples
#   trainer.callbacks.paired_hint_val_viz.num_samples=4          # else: first N
#   trainer.callbacks.paired_hint_val_viz.every_n_validation=5   # less often
#   trainer.callbacks.paired_hint_val_viz.scenes_data_root=/abs/path/to/val_subset
#       # optional: draw from a curated {video,hdmap,static_recon,caption}/<cam>/
#       # <uuid>.* dir instead of the run's val set (indices/N apply to it)
#   trainer.callbacks.paired_hint_val_viz.sweep_values=[0,1,2,3]  # strength sweep
#   trainer.callbacks.paired_hint_val_viz.sweep_axis=guidance     # sweep CFG instead
#   trainer.callbacks.paired_hint_val_viz.show_prompt=true        # put the caption back
_PAIRED_HINT_VAL_VIZ = dict(
    _target_="omnidreams._src.omnidreams.callbacks.paired_hint_val_viz.PairedHintValViz",
    enabled=True,
    every_n_validation=1,
    num_samples=1,
    scene_indices=None,
    num_steps=20,
    # 2.0, not the 5.0 that suited a text-driven CFG axis. Once the static-recon hint is
    # the only embedder with a non-zero dropout rate, the CFG delta *is* the hint's
    # contribution — a dense, spatially structured signal that saturates under
    # extrapolation much earlier than a global text delta. Amplification belongs to the
    # sweep below; guidance stays pinned so the row varies in one thing only.
    guidance=2.0,
    shift=5.0,
    fps=10,
    # GT | HD-map | static-recon | without static hint | with static hint: 5 x 512 = 2560 px,
    # under the H.264 max frame width. Drop it to 384 for a longer sweep.
    panel_width=512,
    sweep_axis="static_scale",
    sweep_values=[0.0, 1.0],
    scenes_data_root=None,
    # False: these experiments train at text.dropout_rate=1.0, so a caption drawn on the
    # strip is a prompt that never reached the forward pass. The scene id already
    # identifies the clip, and the prompt stays in the log line and in scenes.tsv.
    # Matches infer_i2v.py's --show_prompt, which is off by default for the same reason.
    show_prompt=False,
)

# Seeds a zero-init hint branch from x_embedder once the checkpoint is loaded, so the
# branch begins with a usable direction rather than having to find one. See
# omnidreams/callbacks/hint_branch_warm_start.py.
#
# On, because x_embedder is a genuinely good basis for this branch to start from and a
# better-conditioned branch is worth final quality, not just iterations. The scale is the
# part that needs care.
#
# scale=0.01, emphatically not the 0.1 this shipped with first. The hint latent comes
# from the same `self.encode()` as the video latent (joint_causal_cosmos_model_hdmap.py:
# `hdmap_process_method="vae_encoding"`), and x_embedder's first 64 columns are exactly
# its video-latent projection, so seeding from them makes the forward pass
# `x_embedder(xt) + scale * x_embedder_video(static_latent)` — a *clean* latent added on
# top of the noisy input. At high sigma xt carries almost no signal, so the injected
# latent is the dominant *coherent* component of the input long before it is large in
# norm. Judging this by weight-norm ratio ("0.1 is a tenth of natural scale, surely
# faint") is the wrong yardstick: at 0.1 the untrained model simply reproduces the hint —
# observed on the iteration-0 strip, since on_train_start runs before
# run_validation_on_start (trainer.py:229 vs :231).
#
# Why that is a *quality* problem and not just a measurement one: a model that starts in
# the copy solution has no gradient pressure to leave it. Copying is a low flow-matching
# loss over the static part of the frame, which is most of it, and weight decay at this
# lr is inert (~2% shrink over 30k). So it entrenches, and it fails exactly where quality
# is judged — dynamic objects, holes and artefacts in the reconstruction, scenes where
# the hint is worse than the val set's. Clean-hint validation will look great throughout.
#
# 0.01 keeps the direction and drops the injected component well under the noise it is
# added to; hint_lr_multiplier=20 supplies the magnitude within a few hundred iterations
# anyway, so the seed does not need to carry it. Calibration check on the iteration-0
# strip: `static x1` should differ visibly from `static x0` but must NOT look like the
# static-recon panel. If it does, halve the scale. Raise it only against that same check.
_HINT_BRANCH_WARM_START = dict(
    _target_="omnidreams._src.omnidreams.callbacks.hint_branch_warm_start.HintBranchWarmStart",
    enabled=True,
    scale=0.01,
)

# Logs val_flow_loss with vs without the static-recon hint, and their gap — the scalar
# that says whether the model is actually using the branch.
_STATIC_HINT_GAIN_LOG = dict(
    _target_="omnidreams._src.omnidreams.callbacks.static_hint_gain.StaticHintGainLog",
    enabled=True,
)

"""
Mid-training experiments mirroring the SV ancestry's L1b (189-frame teacher) and L2a
(16N causal student-init / chunk2) — both resume from local consolidated `.pt`
checkpoints rather than DCP dirs in object store.

Run via:
    torchrun --nproc_per_node=8 --master_port=12341 -m scripts.train \
        --config=omnidreams/_src/omnidreams/configs/causal_cosmos2/config.py \
        -- experiment="causal_cosmos2_2B_single_view_chunk2_t24_hdmap_vae"
"""


# L2a parallel: 16N causal student-init, chunk2, hdmap+VAE encoding, single front-wide camera.
COSMOS2_2B_DF_HDMAP_VAE_CHUNK2: LazyDict = LazyDict(
    dict(
        defaults=[
            {"override /data_train": "video_local_720p_30fps_93frames_1view"},
            {"override /data_val": "video_local_720p_30fps_93frames_1view"},
            {"override /model": "fsdp_hdmap"},
            {"override /net": "cosmos_v2_2b_causal_hdmap"},
            {"override /conditioner": "video_prediction_multiview_causal_conditioner_per_view_dropout_hdmap"},
            {"override /ckpt_type": "dcp"},
            {"override /optimizer": "adamw"},
            {
                "override /callbacks": [
                    "basic",
                    "wandb",
                    "cluster_speed",
                ]
            },
            {"override /checkpoint": "s3"},
            {"override /tokenizer": "wan2pt1_tokenizer_hf"},
            "_self_",
        ],
        job=dict(
            group="omnidreams",
            name="causal_cosmos2_2B_single_view_chunk2_t24_hdmap_vae",
            wandb_mode="disabled",
        ),
        optimizer=dict(
            lr=3e-5,
            weight_decay=1e-3,
        ),
        scheduler=dict(
            f_max=[0.99],
            f_min=[0.4],
            warm_up_steps=[100],
            cycle_lengths=[400_000],
        ),
        model=dict(
            config=dict(
                # chunk2 student: causal, 2 latent frames per block.
                num_frame_per_block=2,
                max_latent_frames_per_gpu=24,
                state_t=24,
                fsdp_shard_size=8,
                shift=5,
                use_dynamic_shift=False,
                train_time_weight="uniform",
                split_cp_in_model=False,
                # Hdmap conditioning via VAE-encoded bbox channels (16-ch concat).
                hdmap_process_method="vae_encoding",
                hdmap_selection_mode="all",
                min_num_conditional_frames=0,
                max_num_conditional_frames=2,
                denoise_replace_gt_frames=True,
                ema=dict(enabled=False),
                net=dict(
                    additional_concat_ch=16,
                    rope_enable_fps_modulation=False,
                    rope_h_extrapolation_ratio=3.0,
                    rope_w_extrapolation_ratio=3.0,
                    rope_t_extrapolation_ratio=1.0,
                    timestep_scale=0.001,
                ),
                conditioner=dict(
                    text=dict(
                        dropout_rate=0.2,
                        use_empty_string=False,
                    ),
                ),
                text_encoder_class="reason1p1_7B",
                text_encoder_config=dict(
                    embedding_concat_strategy="full_concat",
                    compute_online=True,
                    ckpt_path="s3://bucket/cosmos_reasoning1/pretrained/Qwen_tokenizer/Qwen/Qwen2.5-VL-7B-Instruct",
                    s3_credential_path="credentials/s3_checkpoint.secret",
                ),
            )
        ),
        model_parallel=dict(
            context_parallel_size=4,
        ),
        checkpoint=dict(
            save_iter=10,
            save_to_object_store=dict(enabled=False),
            # Local .pt — bypass object-store load.
            load_from_object_store=dict(enabled=False),
            load_path=S3_URI_L2A_STUDENT_INIT,
            load_training_state=False,
            strict_resume=False,
        ),
        trainer=dict(
            max_iter=150_000,
            logging_iter=10,
            callbacks=dict(
                grad_clip=dict(clip_norm=0.1),
                iter_speed=dict(hit_thres=100),
            ),
        ),
        dataloader_train=dict(
            augmentation_config=dict(
                resolution_hw=(704, 1280),
                num_video_frames=93,
                camera_keys=[
                    "camera_front_wide_120fov",
                ],
            ),
        ),
        upload_reproducible_setup=False,
    ),
    flags={"allow_objects": True},
)


# L1b parallel: 32N bidirectional teacher, chunk-24 (full block), hdmap+VAE encoding,
# 189-frame target window. Local data tops out at 93 frames so the dataloader uses
# that; the model still operates over `state_t=24` latent frames per gpu.
TEACHER_COSMOS2_2B_HDMAP_VAE: LazyDict = LazyDict(
    dict(
        defaults=[
            {"override /data_train": "video_local_720p_30fps_93frames_1view"},
            {"override /data_val": "video_local_720p_30fps_93frames_1view"},
            {"override /model": "fsdp_hdmap"},
            {"override /net": "cosmos_v1_2B_hdmap"},
            {"override /conditioner": "video_prediction_multiview_causal_conditioner_per_view_dropout_hdmap"},
            {"override /ckpt_type": "dcp"},
            {"override /optimizer": "adamw"},
            {
                "override /callbacks": [
                    "basic",
                    "wandb",
                    "cluster_speed",
                ]
            },
            {"override /checkpoint": "s3"},
            {"override /tokenizer": "wan2pt1_tokenizer_hf"},
            "_self_",
        ],
        job=dict(
            group="omnidreams",
            name="teacher_cosmos2_2B_single_view_t24_hdmap_vae",
            wandb_mode="disabled",
        ),
        optimizer=dict(
            lr=3e-5,
            weight_decay=1e-3,
        ),
        scheduler=dict(
            f_max=[0.99],
            f_min=[0.4],
            warm_up_steps=[100],
            cycle_lengths=[400_000],
        ),
        model=dict(
            config=dict(
                # Bidirectional teacher: full-block (state_t == num_frame_per_block).
                num_frame_per_block=24,
                max_latent_frames_per_gpu=24,
                state_t=24,
                fsdp_shard_size=8,
                shift=5,
                use_dynamic_shift=False,
                train_time_weight="uniform",
                split_cp_in_model=True,
                hdmap_process_method="vae_encoding",
                hdmap_selection_mode="all",
                min_num_conditional_frames=0,
                max_num_conditional_frames=2,
                denoise_replace_gt_frames=True,
                ema=dict(enabled=False),
                net=dict(
                    additional_concat_ch=16,
                    additional_init_method="random_init",
                    rope_enable_fps_modulation=False,
                    rope_h_extrapolation_ratio=3.0,
                    rope_w_extrapolation_ratio=3.0,
                    rope_t_extrapolation_ratio=1.0,
                    timestep_scale=0.001,
                ),
                conditioner=dict(
                    text=dict(
                        dropout_rate=0.2,
                        use_empty_string=False,
                    ),
                ),
                text_encoder_class="reason1p1_7B",
                text_encoder_config=dict(
                    embedding_concat_strategy="full_concat",
                    compute_online=True,
                    ckpt_path="s3://bucket/cosmos_reasoning1/pretrained/Qwen_tokenizer/Qwen/Qwen2.5-VL-7B-Instruct",
                    s3_credential_path="credentials/s3_checkpoint.secret",
                ),
            )
        ),
        model_parallel=dict(
            context_parallel_size=8,
        ),
        checkpoint=dict(
            save_iter=1000,
            save_to_object_store=dict(enabled=False),
            load_from_object_store=dict(enabled=False),
            load_path=S3_URI_L1B_TEACHER,
            load_training_state=False,
            strict_resume=False,
        ),
        trainer=dict(
            max_iter=150_000,
            logging_iter=10,
            callbacks=dict(
                grad_clip=dict(clip_norm=0.1),
                iter_speed=dict(hit_thres=100),
            ),
            run_validation=True,
            run_validation_on_start=True,
            validation_iter=100,
            max_val_iter=50,
        ),
        dataloader_train=dict(
            augmentation_config=dict(
                resolution_hw=(704, 1280),
                num_video_frames=93,
                camera_keys=[
                    "camera_front_wide_120fov",
                ],
            ),
        ),
        upload_reproducible_setup=False,
    ),
    flags={"allow_objects": True},
)


# L2a parallel + a second static-recon hint branch alongside hdmap. Both hints
# are VAE-encoded through the same tokenizer as RGB. The hdmap branch keeps the
# legacy `additional_patch_embedding` (loaded from the L2a checkpoint, summed in
# directly); static_recon is a separate, always zero-initialised
# `additional_hint_patch_embeddings` branch (ControlNet zero-conv) — a strict
# no-op at load time that learns its own scale during training. See
# CosmosCausalHdmapDiT.
COSMOS2_2B_DF_HDMAP_STATIC_RECON_VAE_CHUNK2: LazyDict = LazyDict(
    dict(
        defaults=[
            {"override /data_train": "video_local_720p_30fps_93frames_1view"},
            {"override /data_val": "video_local_720p_30fps_93frames_1view"},
            {"override /model": "fsdp_hdmap"},
            {"override /net": "cosmos_v2_2b_causal_hdmap"},
            {
                "override /conditioner": "video_prediction_multiview_causal_conditioner_per_view_dropout_hdmap_static_recon"
            },
            {"override /ckpt_type": "dcp"},
            {"override /optimizer": "adamw"},
            {
                "override /callbacks": [
                    "basic",
                    "wandb",
                    "cluster_speed",
                ]
            },
            {"override /checkpoint": "s3"},
            {"override /tokenizer": "wan2pt1_tokenizer_hf"},
            "_self_",
        ],
        job=dict(
            group="omnidreams",
            name="causal_cosmos2_2B_single_view_chunk2_t24_hdmap_static_recon_vae",
            wandb_mode="disabled",
        ),
        optimizer=dict(
            lr=3e-5,
            weight_decay=1e-3,
            # The static-recon branch is added zero-initialised and contributes nothing
            # until its weights reach their natural scale, 1/sqrt(fan_in) = 1/sqrt(64)
            # ~ 0.125. AdamW's step is normalised — |dw| ~ `lr` per iteration while the
            # gradient keeps its sign, independent of gradient magnitude — so that climb
            # costs ~0.125/lr iterations: ~4.2k at the backbone's 3e-5 (an eighth of a
            # 30k run spent before the branch starts learning anything), ~210 at 20x.
            # Buying those iterations back is the whole point of the multiplier; it is
            # not about the gradients being small. See predict2/utils/optim_instantiate.py.
            #
            # This is also the only knob that shortens the climb — HintBranchWarmStart
            # does not, and is not there for that. At its scale=0.01 it seeds ~0.0012,
            # ~1% of target, so it supplies direction while this multiplier supplies
            # magnitude. See the note on _HINT_BRANCH_WARM_START above for why the seed
            # must stay small.
            #
            # The group keeps this experiment's weight_decay (get_base_optimizer does not
            # special-case it), but do not mistake that for a bound on how loud the branch
            # gets: decoupled decay shrinks weights by (1 - lr*wd) per step, ~2% over a
            # 30k run at 1e-3, against a gradient step of ~lr. grad_clip (clip_norm=0.1)
            # is no help either — one global norm, and scaling all gradients uniformly
            # cancels out of AdamW's normalised step. In practice only the loss limits the
            # branch, and the loss likes it loud: static-recon reconstructs the same scene,
            # so leaning on it is a shortcut past learning dynamics.
            #
            # So watch the `[hint] ||hint||/||x||` line (net.hint_log_every below):
            # settling around ~0.1-0.3 is the branch contributing, a steady climb past ~1
            # is it taking over — and val_static_hint_gain reads that takeover as success,
            # because it measures use of the hint, not video quality. The lever if that
            # happens is this multiplier (drop it to ~5), not the decay.
            hint_lr_multiplier=20.0,
        ),
        scheduler=dict(
            f_max=[0.99],
            f_min=[0.4],
            warm_up_steps=[100],
            cycle_lengths=[400_000],
        ),
        model=dict(
            config=dict(
                # chunk2 student: causal, 2 latent frames per block.
                num_frame_per_block=2,
                max_latent_frames_per_gpu=24,
                state_t=24,
                fsdp_shard_size=8,
                shift=5,
                use_dynamic_shift=False,
                train_time_weight="uniform",
                split_cp_in_model=False,
                # Both hints VAE-encoded via the same tokenizer as RGB.
                hdmap_process_method="vae_encoding",
                hdmap_selection_mode="all",
                preset_hint_keys=["control_input_hdmap_bbox", "control_input_static_recon"],
                min_num_conditional_frames=0,
                max_num_conditional_frames=2,
                denoise_replace_gt_frames=True,
                ema=dict(enabled=False),
                net=dict(
                    hint_channels={
                        "control_input_hdmap_bbox": 16,
                        "control_input_static_recon": 16,
                    },
                    # Log ||hint||/||x|| every N training forwards. A zero-init branch
                    # that is merely undertrained and one that learned nothing look
                    # identical from outside; this ratio separates them.
                    hint_log_every=100,
                    rope_enable_fps_modulation=False,
                    rope_h_extrapolation_ratio=3.0,
                    rope_w_extrapolation_ratio=3.0,
                    rope_t_extrapolation_ratio=1.0,
                    timestep_scale=0.001,
                ),
                conditioner=dict(
                    text=dict(
                        dropout_rate=0.2,
                        use_empty_string=False,
                    ),
                ),
                text_encoder_class="reason1p1_7B",
                text_encoder_config=dict(
                    embedding_concat_strategy="full_concat",
                    compute_online=True,
                    ckpt_path="s3://bucket/cosmos_reasoning1/pretrained/Qwen_tokenizer/Qwen/Qwen2.5-VL-7B-Instruct",
                    s3_credential_path="credentials/s3_checkpoint.secret",
                ),
            )
        ),
        model_parallel=dict(
            # 8 (not the release-default 4) so this divides world size cleanly
            # at every documented launch shape (8/16/32/64 GPUs) and matches
            # the recommended FSDP x CP matrix in
            # skills/run-post-training-sample/SKILL.md — CP=4 would give
            # DP=8 instead of the recommended DP=4 at 32 GPUs (4 nodes).
            context_parallel_size=8,
        ),
        checkpoint=dict(
            save_iter=10,
            save_to_object_store=dict(enabled=False),
            # Local .pt — bypass object-store load.
            load_from_object_store=dict(enabled=False),
            load_path=S3_URI_L2A_STUDENT_INIT,
            load_training_state=False,
            strict_resume=False,
        ),
        trainer=dict(
            max_iter=150_000,
            logging_iter=10,
            callbacks=dict(
                grad_clip=dict(clip_norm=0.1),
                iter_speed=dict(hit_thres=100),
                paired_hint_val_viz=_PAIRED_HINT_VAL_VIZ,
                hint_branch_warm_start=_HINT_BRANCH_WARM_START,
                static_hint_gain_log=_STATIC_HINT_GAIN_LOG,
            ),
        ),
        dataloader_train=dict(
            augmentation_config=dict(
                # Portrait (vertical) source: AV2 front ring camera is mounted
                # rotated, native ~1550x2048 (H>W); resolution_hw target here
                # must stay divisible by 16 (VAE /8 then patch size 2) —
                # 1280x976 is the nearest such target to that native aspect.
                resolution_hw=(1280, 976),
                num_video_frames=93,
                camera_keys=[
                    "camera_front_wide_120fov",
                ],
                camera_static_recon_key_mapping={
                    "camera_front_wide_120fov": DEFAULT_STATIC_RECON_KEY_MAPPING["camera_front_wide_120fov"],
                },
            ),
        ),
        # Mirrors dataloader_train's augmentation_config overrides above.
        # register_local_multiview_dataloader() registers one shared
        # augmentation_config per resolution/fps/frames name under both
        # data_train and data_val, but only dataloader_train gets overridden
        # here — without this dataloader_val block, validation batches fall
        # back to the landscape resolution default and never get
        # control_input_static_recon at all (camera_static_recon_key_mapping
        # stays None), which trips the `hint_key in data_batch` assert in
        # CausalJointCosmosModelHdmap.get_data_and_condition the moment
        # trainer.run_validation is turned on.
        dataloader_val=dict(
            augmentation_config=dict(
                resolution_hw=(1280, 976),
                camera_static_recon_key_mapping={
                    "camera_front_wide_120fov": DEFAULT_STATIC_RECON_KEY_MAPPING["camera_front_wide_120fov"],
                },
            ),
        ),
        upload_reproducible_setup=False,
    ),
    flags={"allow_objects": True},
)


# L1b parallel + the same second (always zero-initialised) static-recon hint
# branch as COSMOS2_2B_DF_HDMAP_STATIC_RECON_VAE_CHUNK2 above.
TEACHER_COSMOS2_2B_HDMAP_STATIC_RECON_VAE: LazyDict = LazyDict(
    dict(
        defaults=[
            {"override /data_train": "video_local_720p_30fps_93frames_1view"},
            {"override /data_val": "video_local_720p_30fps_93frames_1view"},
            {"override /model": "fsdp_hdmap"},
            {"override /net": "cosmos_v1_2B_hdmap"},
            {
                "override /conditioner": "video_prediction_multiview_causal_conditioner_per_view_dropout_hdmap_static_recon"
            },
            {"override /ckpt_type": "dcp"},
            {"override /optimizer": "adamw"},
            {
                "override /callbacks": [
                    "basic",
                    "wandb",
                    "cluster_speed",
                ]
            },
            {"override /checkpoint": "s3"},
            {"override /tokenizer": "wan2pt1_tokenizer_hf"},
            "_self_",
        ],
        job=dict(
            group="omnidreams",
            name="teacher_cosmos2_2B_single_view_t24_hdmap_static_recon_vae",
            wandb_mode="disabled",
        ),
        optimizer=dict(
            lr=3e-5,
            weight_decay=1e-3,
            # The static-recon branch is added zero-initialised and contributes nothing
            # until its weights reach their natural scale, 1/sqrt(fan_in) = 1/sqrt(64)
            # ~ 0.125. AdamW's step is normalised — |dw| ~ `lr` per iteration while the
            # gradient keeps its sign, independent of gradient magnitude — so that climb
            # costs ~0.125/lr iterations: ~4.2k at the backbone's 3e-5 (an eighth of a
            # 30k run spent before the branch starts learning anything), ~210 at 20x.
            # Buying those iterations back is the whole point of the multiplier; it is
            # not about the gradients being small. See predict2/utils/optim_instantiate.py.
            #
            # This is also the only knob that shortens the climb — HintBranchWarmStart
            # does not, and is not there for that. At its scale=0.01 it seeds ~0.0012,
            # ~1% of target, so it supplies direction while this multiplier supplies
            # magnitude. See the note on _HINT_BRANCH_WARM_START above for why the seed
            # must stay small.
            #
            # The group keeps this experiment's weight_decay (get_base_optimizer does not
            # special-case it), but do not mistake that for a bound on how loud the branch
            # gets: decoupled decay shrinks weights by (1 - lr*wd) per step, ~2% over a
            # 30k run at 1e-3, against a gradient step of ~lr. grad_clip (clip_norm=0.1)
            # is no help either — one global norm, and scaling all gradients uniformly
            # cancels out of AdamW's normalised step. In practice only the loss limits the
            # branch, and the loss likes it loud: static-recon reconstructs the same scene,
            # so leaning on it is a shortcut past learning dynamics.
            #
            # So watch the `[hint] ||hint||/||x||` line (net.hint_log_every below):
            # settling around ~0.1-0.3 is the branch contributing, a steady climb past ~1
            # is it taking over — and val_static_hint_gain reads that takeover as success,
            # because it measures use of the hint, not video quality. The lever if that
            # happens is this multiplier (drop it to ~5), not the decay.
            hint_lr_multiplier=20.0,
        ),
        scheduler=dict(
            f_max=[0.99],
            f_min=[0.4],
            warm_up_steps=[100],
            cycle_lengths=[400_000],
        ),
        model=dict(
            config=dict(
                # Bidirectional teacher: full-block (state_t == num_frame_per_block).
                num_frame_per_block=24,
                max_latent_frames_per_gpu=24,
                state_t=24,
                fsdp_shard_size=8,
                shift=5,
                use_dynamic_shift=False,
                train_time_weight="uniform",
                split_cp_in_model=True,
                hdmap_process_method="vae_encoding",
                hdmap_selection_mode="all",
                preset_hint_keys=["control_input_hdmap_bbox", "control_input_static_recon"],
                min_num_conditional_frames=0,
                max_num_conditional_frames=2,
                denoise_replace_gt_frames=True,
                ema=dict(enabled=False),
                net=dict(
                    hint_channels={
                        "control_input_hdmap_bbox": 16,
                        "control_input_static_recon": 16,
                    },
                    # Log ||hint||/||x|| every N training forwards. A zero-init branch
                    # that is merely undertrained and one that learned nothing look
                    # identical from outside; this ratio separates them.
                    hint_log_every=100,
                    additional_init_method="random_init",
                    rope_enable_fps_modulation=False,
                    rope_h_extrapolation_ratio=3.0,
                    rope_w_extrapolation_ratio=3.0,
                    rope_t_extrapolation_ratio=1.0,
                    timestep_scale=0.001,
                ),
                conditioner=dict(
                    text=dict(
                        dropout_rate=0.2,
                        use_empty_string=False,
                    ),
                ),
                text_encoder_class="reason1p1_7B",
                text_encoder_config=dict(
                    embedding_concat_strategy="full_concat",
                    compute_online=True,
                    ckpt_path="s3://bucket/cosmos_reasoning1/pretrained/Qwen_tokenizer/Qwen/Qwen2.5-VL-7B-Instruct",
                    s3_credential_path="credentials/s3_checkpoint.secret",
                ),
            )
        ),
        model_parallel=dict(
            context_parallel_size=8,
        ),
        checkpoint=dict(
            save_iter=1000,
            save_to_object_store=dict(enabled=False),
            load_from_object_store=dict(enabled=False),
            load_path=S3_URI_L1B_TEACHER,
            load_training_state=False,
            strict_resume=False,
        ),
        trainer=dict(
            max_iter=150_000,
            logging_iter=10,
            callbacks=dict(
                grad_clip=dict(clip_norm=0.1),
                iter_speed=dict(hit_thres=100),
                paired_hint_val_viz=_PAIRED_HINT_VAL_VIZ,
                hint_branch_warm_start=_HINT_BRANCH_WARM_START,
                static_hint_gain_log=_STATIC_HINT_GAIN_LOG,
            ),
            run_validation=True,
            run_validation_on_start=True,
            validation_iter=100,
            max_val_iter=50,
        ),
        dataloader_train=dict(
            augmentation_config=dict(
                # Portrait (vertical) source: AV2 front ring camera is mounted
                # rotated, native ~1550x2048 (H>W); resolution_hw target here
                # must stay divisible by 16 (VAE /8 then patch size 2) —
                # 1280x976 is the nearest such target to that native aspect.
                resolution_hw=(1280, 976),
                num_video_frames=93,
                camera_keys=[
                    "camera_front_wide_120fov",
                ],
                camera_static_recon_key_mapping={
                    "camera_front_wide_120fov": DEFAULT_STATIC_RECON_KEY_MAPPING["camera_front_wide_120fov"],
                },
            ),
        ),
        # Mirrors dataloader_train's augmentation_config overrides above —
        # required here (unlike the plain-hdmap TEACHER_COSMOS2_2B_HDMAP_VAE)
        # because trainer.run_validation=True is already on by default for
        # this experiment (see trainer= below). Without this block,
        # dataloader_val falls back to the landscape resolution default and
        # never gets control_input_static_recon (camera_static_recon_key_mapping
        # stays None), which trips the `hint_key in data_batch` assert in
        # CausalJointCosmosModelHdmap.get_data_and_condition on the very
        # first validation pass.
        dataloader_val=dict(
            augmentation_config=dict(
                resolution_hw=(1280, 976),
                camera_static_recon_key_mapping={
                    "camera_front_wide_120fov": DEFAULT_STATIC_RECON_KEY_MAPPING["camera_front_wide_120fov"],
                },
            ),
        ),
        upload_reproducible_setup=False,
    ),
    flags={"allow_objects": True},
)


cs = ConfigStore.instance()
for _item in [
    COSMOS2_2B_DF_HDMAP_VAE_CHUNK2,
    TEACHER_COSMOS2_2B_HDMAP_VAE,
    COSMOS2_2B_DF_HDMAP_STATIC_RECON_VAE_CHUNK2,
    TEACHER_COSMOS2_2B_HDMAP_STATIC_RECON_VAE,
]:
    cs.store(group="experiment", package="_global_", name=_item["job"]["name"], node=_item)
