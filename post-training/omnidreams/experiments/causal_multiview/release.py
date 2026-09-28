# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import os

from hydra.core.config_store import ConfigStore
from omnidreams.checkpoints_omnidreams import UUID_L1B_TEACHER, register_checkpoints

register_checkpoints()


from omnidreams._src.imaginaire.lazy_config import LazyDict
from omnidreams._src.imaginaire.lazy_config import LazyCall as L
from omnidreams._src.omnidreams.callbacks.control_branch_stats import ControlBranchStats
from omnidreams._src.omnidreams.callbacks.cross_view_stats import CrossViewStats
from omnidreams._src.omnidreams.callbacks.tensorboard_logger import TensorBoardLogger
from omnidreams._src.omnidreams.callbacks.val_loss_computation import ValLossComputation
from omnidreams._src.omnidreams.configs.causal_cosmos2.defaults.dataloader import (
    AV2_FRONTAL_CAMERAS,
    DEFAULT_STATIC_RECON_KEY_MAPPING,
)
from omnidreams._src.omnidreams.configs.causal_cosmos2_multiview.defaults.net import AV2_3FRONTAL_CAMERA_TO_VIEW_ID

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

S3_URI_COSMOS_PREDICT25_2B_MV = (
    "s3://bucket/cosmos_predict2_multiview/cosmos2_mv/"
    "buttercup_predict2p5_2b_7views_res720p_fps30_t8_joint_"
    "alpamayo1capviewprefix_allcapsviewprefix_29frames_nofps_"
    "uniform_dropoutt0-0/checkpoints/iter_000012000/model"
)


def _stage_checkpoint(env_var: str) -> str:
    return os.environ.get(env_var, "")


PATH_STAGE_1A_CHECKPOINT = _stage_checkpoint("MV_CKPT_STAGE_1A")
PATH_STAGE_1B_CHECKPOINT = _stage_checkpoint("MV_CKPT_STAGE_1B")
PATH_STAGE_1C_93F_CHECKPOINT = _stage_checkpoint("MV_CKPT_STAGE_1C_93F")
PATH_STAGE_2A_PHASEA_CHECKPOINT = _stage_checkpoint("MV_CKPT_STAGE_2A_PHASEA")
# Single-view teacher fine-tuned with the static-recon hint (hdmap + static_recon branches).
PATH_SV_STATIC_CHECKPOINT = _stage_checkpoint("MV_CKPT_SV_STATIC")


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
                split_cp_in_model=False,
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
            # load_path=S3_URI_COSMOS_PREDICT25_2B_BASE,
            load_path=S3_URI_COSMOS_PREDICT25_2B_MV,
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
                tensorboard=L(TensorBoardLogger)(every_n=10),
                val_loss_computation=L(ValLossComputation)(enabled=True, dump_jsonl=True),
            ),
            run_validation=True,
            run_validation_on_start=True,
            validation_iter=1000,
            max_val_iter=8,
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
                # split_cp_in_model=True,
                split_cp_in_model=False,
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
                tensorboard=L(TensorBoardLogger)(every_n=10),
                val_loss_computation=L(ValLossComputation)(enabled=True, dump_jsonl=True),
                cross_view_stats=L(CrossViewStats)(every_n=100, measure_activations=True, dump_jsonl=True),
            ),
            run_validation=True,
            run_validation_on_start=True,
            validation_iter=1000,
            max_val_iter=8,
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
                    split_cp_in_model=False,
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
                    tensorboard=L(TensorBoardLogger)(every_n=10),
                    val_loss_computation=L(ValLossComputation)(enabled=True, dump_jsonl=True),
                    cross_view_stats=L(CrossViewStats)(every_n=100, measure_activations=True, dump_jsonl=True),
                    control_branch_stats=L(ControlBranchStats)(every_n=100, dump_jsonl=True),
                ),
                run_validation=True,
                run_validation_on_start=True,
                validation_iter=1000,
                max_val_iter=8,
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

# Phase 2 variant for AV2: the exported clips are 155-158 frames, too short for the
# paper's 189-frame window. 153 is the longest window that fits every clip and keeps
# state_t integral ((153-1)/4 + 1 = 39).
STAGE_1C_MV_HDMAP_153F: LazyDict = _stage_1c_hdmap(
    name="mv_1c_hdmap_teacher_cosmos2_2B_3frontal_153f",
    num_video_frames="153frames",
    state_t=39,
    load_path=PATH_STAGE_1C_93F_CHECKPOINT,
)

# stage 1c_t with temporal cross view attention
STAGE_1C_MV_CROSSVIEW_TEMPORAL: LazyDict = LazyDict(
    {
        **STAGE_1C_MV_HDMAP_93F,
        "defaults": [
            {"override /net": "bidirectional_crossview_cosmos_hdmap_temporal_3frontal"}
            if not isinstance(_d, str) and "override /net" in _d
            else _d
            for _d in STAGE_1C_MV_HDMAP_93F["defaults"]
        ],
        "job": dict(
            group="omnidreams_mv",
            name="mv_1c_temporal_crossview_cosmos2_2B_3frontal",
            wandb_mode="disabled",
        ),
        "checkpoint": dict(
            **{k: v for k, v in STAGE_1C_MV_HDMAP_93F["checkpoint"].items() if k != "load_path"},
            load_path=PATH_STAGE_1B_CHECKPOINT,
        ),
    },
    flags={"allow_objects": True},
)

# fp32 parameters + FSDP2 mixed precision (bf16 compute) for the temporal runs: with bf16 parameters AdamW at
# lr 3e-5 cannot move weights above ~0.008 in magnitude (dt_bias stayed at its init). Other stages unchanged.
STAGE_1C_MV_CROSSVIEW_TEMPORAL.model.config.fsdp_fp32_params = True

# Same as 1c_t, but every block keeps its per-frame cross-view and gains a second, temporal one.
STAGE_1C_MV_CROSSVIEW_DUAL_TEMPORAL: LazyDict = LazyDict(
    {
        **STAGE_1C_MV_CROSSVIEW_TEMPORAL,
        "defaults": [
            {"override /net": "bidirectional_crossview_cosmos_hdmap_dual_temporal_3frontal"}
            if not isinstance(_d, str) and "override /net" in _d
            else _d
            for _d in STAGE_1C_MV_CROSSVIEW_TEMPORAL["defaults"]
        ],
        "job": dict(
            group="omnidreams_mv",
            name="mv_1c_dual_temporal_crossview_cosmos2_2B_3frontal",
            wandb_mode="disabled",
        ),
    },
    flags={"allow_objects": True},
)


# Stage 1c-sv1: SV omni teacher + the classic per-frame omni cross-view block with the adjacent-camera map
# (left <-> centre <-> right), HD-map branch always on (no control gate, so the SV teacher's trained HD-map branch
# works from step 0), fp32 parameters. First-frame condition per sample:
#   one camera 60% (centre 40 / left 10 / right 10), all three 30%, none 10%.
# use_video_condition dropout is off: it zeroed the conditional frames while the mask still said "conditioned",
# a state inference never produces (edit_for_inference forces it on); "none" is now an explicit, masked case.
STAGE_1C_MV_SV_CROSSVIEW_MIXCOND: LazyDict = LazyDict(
    {
        **STAGE_1C_MV_HDMAP_93F,
        "job": dict(
            group="omnidreams_mv",
            name="mv_1c_sv_crossview_mixcond_cosmos2_2B_3frontal",
            wandb_mode="disabled",
        ),
        "checkpoint": dict(
            **{k: v for k, v in STAGE_1C_MV_HDMAP_93F["checkpoint"].items() if k != "load_path"},
            load_path=UUID_L1B_TEACHER,  # SV teacher: no cross-view / view embeddings yet -> strict_resume=False
        ),
    },
    flags={"allow_objects": True},
)
_cfg = STAGE_1C_MV_SV_CROSSVIEW_MIXCOND.model.config
_cfg.net.use_control_gate = False
# _cfg.fsdp_fp32_params = True
_cfg.single_view_condition_probs = {
    AV2_3FRONTAL_CAMERA_TO_VIEW_ID["camera_ring_front_center"]: 0.4,
    AV2_3FRONTAL_CAMERA_TO_VIEW_ID["camera_ring_front_left"]: 0.1,
    AV2_3FRONTAL_CAMERA_TO_VIEW_ID["camera_ring_front_right"]: 0.1,
}
_cfg.all_views_condition_prob = 0.3  # leftover 0.1: no conditional frame
_cfg.conditioner.use_video_condition = dict(dropout_rate=0.0)


def _with_cross_view_lr(stage: LazyDict, name: str, cross_view_lr: float) -> LazyDict:
    """Same run, but the cross-view branch (every parameter under *cross_view_attn*: q/k/v/output_proj, norms,
    dt_bias, layer_norm_cross_view_attn) gets its own lr; the pretrained rest keeps the stage lr (3e-5).
    The LambdaLR scheduler applies the same warm-up/decay factor to every param group."""
    out = LazyDict(
        {
            **stage,
            "defaults": [
                {"override /optimizer": "adamw_lr_overrides"}
                if not isinstance(_d, str) and "override /optimizer" in _d
                else _d
                for _d in stage["defaults"]
            ],
            "job": dict(group="omnidreams_mv", name=name, wandb_mode="disabled"),
        },
        flags={"allow_objects": True},
    )
    out.optimizer.lr_overrides = [{"pattern": "cross_view_attn", "lr": cross_view_lr}]
    return out


# 1c-sv1 with a faster cross-view branch: x3.3 and x10 the base lr
STAGE_1C_MV_SV_CROSSVIEW_MIXCOND_CVLR_1E4 = _with_cross_view_lr(
    STAGE_1C_MV_SV_CROSSVIEW_MIXCOND, "mv_1c_sv_crossview_mixcond_cvlr1e-4_cosmos2_2B_3frontal", 1e-4
)
STAGE_1C_MV_SV_CROSSVIEW_MIXCOND_CVLR_3E4 = _with_cross_view_lr(
    STAGE_1C_MV_SV_CROSSVIEW_MIXCOND, "mv_1c_sv_crossview_mixcond_cvlr3e-4_cosmos2_2B_3frontal", 3e-4
)


# Stage 1c-static: MV teacher initialised from the SV teacher that was fine-tuned with the static-recon hint,
# trained on MV static-recon. Standalone config (not derived from another stage).
#   - net: per-frame cross-view block with the adjacent-camera map (new, zero-init output projection);
#     hdmap branch and static_recon branch load from the SV checkpoint by key (additional_patch_embedding,
#     additional_hint_patch_embeddings.control_input_static_recon), no control gate so both work from step 0.
#   - static_recon is dropped with p=0.3 by the conditioner (zero latent), hdmap is always on.
#   - conditional frames as in the SV static-recon teacher: 0 / 1 / 2 latent frames with p = 0.5 / 0.25 / 0.25,
#     one draw per sample shared by all cameras; use_video_condition keeps the default dropout (0.2) as in SV.
_STATIC_RECON_3FRONTAL: dict[str, str] = {cam: DEFAULT_STATIC_RECON_KEY_MAPPING[cam] for cam in AV2_FRONTAL_CAMERAS}

STAGE_1C_MV_STATIC: LazyDict = LazyDict(
    dict(
        defaults=[
            {"override /data_train": "video_local_720p_30fps_93frames_3frontal"},
            {"override /data_val": "video_local_720p_30fps_93frames_3frontal"},
            {"override /model": "fsdp_hdmap"},
            {"override /net": "bidirectional_crossview_cosmos_hdmap_3frontal"},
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
            group="omnidreams_mv",
            name="mv_1c_static_cosmos2_2B_3frontal",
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
                fsdp_fp32_params=False,
                shift=5,
                use_dynamic_shift=False,
                train_time_weight="uniform",
                split_cp_in_model=False,
                hdmap_process_method="vae_encoding",
                hdmap_selection_mode="all",
                preset_hint_keys=["control_input_hdmap_bbox", "control_input_static_recon"],
                min_num_conditional_frames_per_view=0,
                max_num_conditional_frames_per_view=2,
                conditional_frames_probs={0: 0.5, 1: 0.25, 2: 0.25},
                view_condition_dropout_max=0,
                denoise_replace_gt_frames=True,
                ema=dict(enabled=False),
                net=dict(
                    state_t=24,
                    hint_channels={
                        "control_input_hdmap_bbox": 16,
                        "control_input_static_recon": 16,
                    },
                    use_control_gate=False,
                    rope_enable_fps_modulation=False,
                    rope_h_extrapolation_ratio=3.0,
                    rope_w_extrapolation_ratio=3.0,
                    rope_t_extrapolation_ratio=1.0,
                    timestep_scale=0.001,
                ),
                conditioner=dict(
                    text=dict(
                        dropout_rate=0.8,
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
            load_path=PATH_SV_STATIC_CHECKPOINT,
            load_training_state=False,
            # cross-view attention and view embeddings are new relative to the SV checkpoint
            strict_resume=False,
        ),
        trainer=dict(
            max_iter=150_000,
            logging_iter=10,
            callbacks=dict(
                grad_clip=dict(clip_norm=0.1),
                iter_speed=dict(hit_thres=100),
                tensorboard=L(TensorBoardLogger)(every_n=10),
                val_loss_computation=L(ValLossComputation)(enabled=True, dump_jsonl=True),
                cross_view_stats=L(CrossViewStats)(every_n=100, measure_activations=True, dump_jsonl=True),
            ),
            run_validation=True,
            run_validation_on_start=True,
            validation_iter=1000,
            max_val_iter=8,
        ),
        # Both loaders need the mapping: without it the batch has no control_input_static_recon and
        # CausalJointCosmosMVModelHdmap asserts on the preset hint key. Clips without static_recon for
        # every camera are dropped from the dataset.
        # Data: omnidreams_mv/av2_static (MV clips aligned to the static renders); hdmap from its colored render.
        dataloader_train=dict(
            hdmap_subdir="hdmap_random_color",
            augmentation_config=dict(camera_static_recon_key_mapping=_STATIC_RECON_3FRONTAL),
        ),
        dataloader_val=dict(
            hdmap_subdir="hdmap_random_color",
            augmentation_config=dict(camera_static_recon_key_mapping=_STATIC_RECON_3FRONTAL),
        ),
        upload_reproducible_setup=False,
    ),
    flags={"allow_objects": True},
)


# Stage 2a — mid-training for autoregressive generation (causal student-init).
def _stage_2a_causal(name: str, hdmap: bool, load_path: str) -> LazyDict:
    model_config = dict(
        # Block-autoregressive causal student: chunk-2.
        num_frame_per_block=2,
        max_latent_frames_per_gpu=24,
        state_t=24,
        fsdp_shard_size=8,
        shift=5,
        use_dynamic_shift=False,
        train_time_weight="uniform",
        # Broadcast-only CP for the causal student (matches SV student).
        split_cp_in_model=False,
        # Diffusion Forcing: independent per-frame diffusion times.
        noise_scheme="diffusion_forcing",
        # Extra validation pass with a per-block noise ramp, which is what an
        # autoregressive rollout actually sees. Only comparable between causal
        # checkpoints, not against the bidirectional 1c teacher.
        val_staircase=True,
        min_num_conditional_frames_per_view=0,
        max_num_conditional_frames_per_view=2,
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
    if hdmap:
        model_config["hdmap_process_method"] = "vae_encoding"
        model_config["hdmap_selection_mode"] = "all"

    model_group = "fsdp_hdmap" if hdmap else "fsdp"
    net_name = "causal_crossview_cosmos_hdmap_3frontal" if hdmap else "causal_crossview_cosmos_3frontal"
    conditioner_name = (
        "video_prediction_multiview_causal_conditioner_per_view_dropout_hdmap"
        if hdmap
        else "video_prediction_multiview_causal_conditioner_per_view_dropout"
    )

    return LazyDict(
        dict(
            defaults=[
                {"override /data_train": "video_local_720p_30fps_93frames_3frontal"},
                {"override /data_val": "video_local_720p_30fps_93frames_3frontal"},
                {"override /model": model_group},
                {"override /net": net_name},
                {"override /conditioner": conditioner_name},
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
            model=dict(config=model_config),
            model_parallel=dict(
                context_parallel_size=4,
            ),
            checkpoint=dict(
                save_iter=1000,
                save_to_object_store=dict(enabled=False),
                load_from_object_store=dict(enabled=False),
                load_path=load_path,
                load_training_state=False,
                strict_resume=False,
            ),
            trainer=dict(
                max_iter=150_000,
                logging_iter=10,
                callbacks=dict(
                    grad_clip=dict(clip_norm=0.1),
                    iter_speed=dict(hit_thres=100),
                    val_loss_computation=L(ValLossComputation)(enabled=True, dump_jsonl=True),
                    # Idle unless the net has an HD-map control gate (phase B only).
                    control_branch_stats=L(ControlBranchStats)(every_n=100, dump_jsonl=True),
                ),
                run_validation=True,
                run_validation_on_start=True,
                validation_iter=1000,
                max_val_iter=8,
            ),
            upload_reproducible_setup=False,
        ),
        flags={"allow_objects": True},
    )


# Phase A: causal DF, no world-scenario control, resume from bidirectional 1b.
STAGE_2A_CAUSAL_DF: LazyDict = _stage_2a_causal(
    name="mv_2a_causal_df_chunk2_cosmos2_2B_3frontal",
    hdmap=False,
    load_path=PATH_STAGE_1B_CHECKPOINT,
)

# Phase B: add HD-map control branch, continue DF, resume from phase A.
STAGE_2A_CAUSAL_DF_HDMAP: LazyDict = _stage_2a_causal(
    name="mv_2a_causal_df_chunk2_hdmap_cosmos2_2B_3frontal",
    hdmap=True,
    load_path=PATH_STAGE_2A_PHASEA_CHECKPOINT,
)


cs = ConfigStore.instance()
for _item in [
    STAGE_1A_MV_VIEW_EMB,
    STAGE_1B_MV_CROSSVIEW,
    STAGE_1C_MV_CROSSVIEW_TEMPORAL,
    STAGE_1C_MV_CROSSVIEW_DUAL_TEMPORAL,
    STAGE_1C_MV_SV_CROSSVIEW_MIXCOND,
    STAGE_1C_MV_SV_CROSSVIEW_MIXCOND_CVLR_1E4,
    STAGE_1C_MV_SV_CROSSVIEW_MIXCOND_CVLR_3E4,
    STAGE_1C_MV_STATIC,
    STAGE_1C_MV_HDMAP_93F,
    STAGE_1C_MV_HDMAP_153F,
    STAGE_1C_MV_HDMAP_189F,
    STAGE_2A_CAUSAL_DF,
    STAGE_2A_CAUSAL_DF_HDMAP,
]:
    cs.store(group="experiment", package="_global_", name=_item["job"]["name"], node=_item)
