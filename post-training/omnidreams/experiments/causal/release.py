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
_PAIRED_HINT_VAL_VIZ = dict(
    _target_="omnidreams._src.omnidreams.callbacks.paired_hint_val_viz.PairedHintValViz",
    enabled=True,
    every_n_validation=1,
    num_samples=1,
    scene_indices=None,
    num_steps=20,
    guidance=5.0,
    shift=5.0,
    fps=10,
    panel_width=640,
    save_without_static=True,
    scenes_data_root=None,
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
