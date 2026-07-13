# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from hydra.core.config_store import ConfigStore
from omnidreams.checkpoints_omnidreams import register_checkpoints

register_checkpoints()


from omnidreams._src.imaginaire.lazy_config import LazyDict

# Cosmos-Predict2.5-2B base (pre-trained, rectified-flow T2V). Registered in
# `cosmos_oss.checkpoints_predict2`; `download_checkpoint(uri)` resolves this s3
# URI to the local HF cache path. Stage 1a starts from this checkpoint and adds
# the (fresh, zero-init-projected) learnable view embeddings.
S3_URI_COSMOS_PREDICT25_2B_BASE = (
    "s3://bucket/cosmos_diffusion_v2/official_runs_vid2vid/"
    "Stage-c_pt_4-reason_embeddings-v1p1-Index-26-Size-2B-Res-720-Fps-16-Note-"
    "T2V_high_sigma_loss_reweighted_1_1_rectified_flow_only_resume2/"
    "checkpoints/iter_000023000/model"
)

PATH_STAGE_1A_CHECKPOINT = "path to stage-1a checkpoint iter dir>/model"
PATH_STAGE_1B_CHECKPOINT = "path to stage-1b checkpoint iter dir>/model"
PATH_STAGE_1C_93F_CHECKPOINT = "path to stage-1c 93-frame checkpoint iter dir>/model"



# Stage 1a — multi-view adaptation, view-embedding phase
STAGE_1A_MV_VIEW_EMB: LazyDict = LazyDict(
    dict(
        defaults=[
            {"override /data_train": "video_local_720p_30fps_93frames_3frontal"},
            {"override /data_val": "video_local_720p_30fps_93frames_3frontal"},
            {"override /model": "fsdp"},
            {"override /net": "bidirectional_crossview_cosmos_view_emb"},
            {"override /conditioner": "video_prediction_multiview_causal_conditioner_per_view_dropout"},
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
            group="omnidreams_mv",
            name="mv_1a_view_emb_cosmos2_2B_3frontal",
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
                # Bidirectional: full-block (num_frame_per_block == state_t).
                num_frame_per_block=24,
                max_latent_frames_per_gpu=24,
                state_t=24,
                fsdp_shard_size=8,
                shift=5,
                use_dynamic_shift=False,
                train_time_weight="uniform",
                split_cp_in_model=True,
                # 1:1 text-to-video (0 conditional frames) / image-to-video
                # (1 first-frame conditional frame) mixture.
                min_num_conditional_frames_per_view=0,
                max_num_conditional_frames_per_view=1,
                conditional_frames_probs={0: 0.5, 1: 0.5},
                view_condition_dropout_max=0,
                denoise_replace_gt_frames=True,
                ema=dict(enabled=False),
                net=dict(
                    state_t=24,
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
            load_path=S3_URI_COSMOS_PREDICT25_2B_BASE,
            load_training_state=False,
            # New view-embedding params are absent from the base checkpoint.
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
        upload_reproducible_setup=False,
    ),
    flags={"allow_objects": True},
)


# Stage 1b — multi-view adaptation, cross-view-attention phase
STAGE_1B_MV_CROSSVIEW: LazyDict = LazyDict(
    dict(
        defaults=[
            {"override /data_train": "video_local_720p_30fps_93frames_3frontal"},
            {"override /data_val": "video_local_720p_30fps_93frames_3frontal"},
            {"override /model": "fsdp"},
            {"override /net": "bidirectional_crossview_cosmos_3frontal"},
            {"override /conditioner": "video_prediction_multiview_causal_conditioner_per_view_dropout"},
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
            group="omnidreams_mv",
            name="mv_1b_crossview_cosmos2_2B_3frontal",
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
                # Bidirectional: full-block (num_frame_per_block == state_t).
                num_frame_per_block=24,
                max_latent_frames_per_gpu=24,
                state_t=24,
                fsdp_shard_size=8,
                shift=5,
                use_dynamic_shift=False,
                train_time_weight="uniform",
                split_cp_in_model=True,
                # 1:1 text-to-video / image-to-video mixture.
                min_num_conditional_frames_per_view=0,
                max_num_conditional_frames_per_view=1,
                conditional_frames_probs={0: 0.5, 1: 0.5},
                view_condition_dropout_max=0,
                denoise_replace_gt_frames=True,
                ema=dict(enabled=False),
                net=dict(
                    state_t=24,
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
            load_path=PATH_STAGE_1A_CHECKPOINT,
            load_training_state=False,
            # Cross-view attention params are new relative to the 1a checkpoint.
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
        upload_reproducible_setup=False,
    ),
    flags={"allow_objects": True},
)


# Stage 1c — world-scenario / HD-map control (produces the L1b MV teacher)
def _stage_1c_hdmap(name: str, num_video_frames: str, state_t: int, load_path: str) -> LazyDict:
    return LazyDict(
        dict(
            defaults=[
                {"override /data_train": f"video_local_720p_30fps_{num_video_frames}_3frontal"},
                {"override /data_val": f"video_local_720p_30fps_{num_video_frames}_3frontal"},
                {"override /model": "fsdp_hdmap"},
                {"override /net": "bidirectional_crossview_cosmos_hdmap_3frontal"},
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
                group="omnidreams_mv",
                name=name,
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
                    # Bidirectional: full-block (num_frame_per_block == state_t).
                    num_frame_per_block=state_t,
                    max_latent_frames_per_gpu=state_t,
                    state_t=state_t,
                    fsdp_shard_size=8,
                    shift=5,
                    use_dynamic_shift=False,
                    train_time_weight="uniform",
                    split_cp_in_model=True,
                    # HD-map (world-scenario) control via VAE-encoded bbox channels.
                    hdmap_process_method="vae_encoding",
                    hdmap_selection_mode="all",
                    # 1:1 text-to-video / image-to-video mixture (keeps first-frame
                    # conditioning for the downstream i2v student).
                    min_num_conditional_frames_per_view=0,
                    max_num_conditional_frames_per_view=1,
                    conditional_frames_probs={0: 0.5, 1: 0.5},
                    view_condition_dropout_max=0,
                    denoise_replace_gt_frames=True,
                    ema=dict(enabled=False),
                    net=dict(
                        state_t=state_t,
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
                load_path=load_path,
                load_training_state=False,
                # The HD-map control branch (and, for phase 1, its params) is new
                # relative to the resumed checkpoint.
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
            upload_reproducible_setup=False,
        ),
        flags={"allow_objects": True},
    )


# Phase 1: 93-frame clips (state_t = (93-1)/4 + 1 = 24), resume from 1b.
STAGE_1C_MV_HDMAP_93F: LazyDict = _stage_1c_hdmap(
    name="mv_1c_hdmap_teacher_cosmos2_2B_3frontal_93f",
    num_video_frames="93frames",
    state_t=24,
    load_path=PATH_STAGE_1B_CHECKPOINT,
)

# Phase 2: 189-frame clips (state_t = (189-1)/4 + 1 = 48), resume from phase 1.
STAGE_1C_MV_HDMAP_189F: LazyDict = _stage_1c_hdmap(
    name="mv_1c_hdmap_teacher_cosmos2_2B_3frontal_189f",
    num_video_frames="189frames",
    state_t=48,
    load_path=PATH_STAGE_1C_93F_CHECKPOINT,
)


cs = ConfigStore.instance()
for _item in [
    STAGE_1A_MV_VIEW_EMB,
    STAGE_1B_MV_CROSSVIEW,
    STAGE_1C_MV_HDMAP_93F,
    STAGE_1C_MV_HDMAP_189F,
]:
    cs.store(group="experiment", package="_global_", name=_item["job"]["name"], node=_item)
