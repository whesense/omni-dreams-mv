# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import copy

from hydra.core.config_store import ConfigStore

from omnidreams._src.imaginaire.lazy_config import LazyCall as L
from omnidreams._src.imaginaire.lazy_config import LazyDict
from omnidreams._src.predict2.networks.minimal_v4_dit import SACConfig
from omnidreams._src.omnidreams.networks.bidirectional_crossview_cosmos import BidirectionalCrossViewCosmosDiT
from omnidreams._src.omnidreams.networks.causal_crossview_cosmos import CausalCrossViewCosmosDiT
from omnidreams._src.omnidreams.configs.causal_cosmos2.defaults.dataloader import AV2_FRONTAL_CAMERAS
from omnidreams._src.omnidreams.networks.causal_crossview_hdmap_cosmos import (
    CausalCrossViewCosmosDiTHDMapConcat,
)
from omnidreams._src.omnidreams.networks.bidirectional_crossview_hdmap_cosmos import (
    BidirectionalCrossViewCosmosDiTHDMapConcat,
)

AV2_3FRONTAL_CAMERA_TO_VIEW_ID: dict[str, int] = {
    name: i for i, name in enumerate(AV2_FRONTAL_CAMERAS)
}
# AV2_3FRONTAL_CROSS_VIEW_ATTN_MAP: dict[str, list[str]] = {
#     cam: [other for other in AV2_FRONTAL_CAMERAS if other != cam] for cam in AV2_FRONTAL_CAMERAS
# }
AV2_3FRONTAL_CROSS_VIEW_ATTN_MAP = {
    "camera_ring_front_left":   ["camera_ring_front_center"],
    "camera_ring_front_center": ["camera_ring_front_left", "camera_ring_front_right"],
    "camera_ring_front_right":  ["camera_ring_front_center"],
}

COSMOS_V2_2B_NET_MININET: LazyDict = L(CausalCrossViewCosmosDiT)(
    max_img_h=240,
    max_img_w=240,
    max_frames=128,
    in_channels=16,
    out_channels=16,
    patch_spatial=2,
    patch_temporal=1,
    model_channels=2048,
    num_blocks=28,
    num_layers=28,
    num_heads=16,
    concat_padding_mask=True,
    pos_emb_cls="rope3d",
    pos_emb_learnable=True,
    pos_emb_interpolation="crop",
    use_adaln_lora=True,
    adaln_lora_dim=256,
    # atten_backend="minimal_a2a",
    extra_per_block_abs_pos_emb=False,
    rope_h_extrapolation_ratio=1.0,
    rope_w_extrapolation_ratio=1.0,
    rope_t_extrapolation_ratio=1.0,
    # fp32_timestep_modulation=True,
    # fp32_rope=True,
    sac_config=SACConfig(mode="block_wise"),
    use_crossattn_projection=True,
    crossattn_proj_in_channels=100352,
    crossattn_emb_channels=1024,
    use_wan_fp32_strategy=True,
    n_cameras_emb=7,
    view_condition_dim=6,
    concat_view_embedding=False,
    adaln_view_embedding=True,
    enable_cross_view_attn=True,
    layer_mask=None,
    postpone_checkpoint=False,
)

COSMOS_V2_2B_NET_MININET_HDMAP: LazyDict = L(CausalCrossViewCosmosDiTHDMapConcat)(
    max_img_h=240,
    max_img_w=240,
    max_frames=128,
    in_channels=16,
    out_channels=16,
    patch_spatial=2,
    patch_temporal=1,
    model_channels=2048,
    num_blocks=28,
    num_layers=28,
    num_heads=16,
    concat_padding_mask=True,
    pos_emb_cls="rope3d",
    pos_emb_learnable=True,
    pos_emb_interpolation="crop",
    use_adaln_lora=True,
    adaln_lora_dim=256,
    # atten_backend="minimal_a2a",
    extra_per_block_abs_pos_emb=False,
    rope_h_extrapolation_ratio=1.0,
    rope_w_extrapolation_ratio=1.0,
    rope_t_extrapolation_ratio=1.0,
    # fp32_timestep_modulation=True,
    # fp32_rope=True,
    sac_config=SACConfig(mode="block_wise"),
    use_crossattn_projection=True,
    crossattn_proj_in_channels=100352,
    crossattn_emb_channels=1024,
    use_wan_fp32_strategy=True,
    n_cameras_emb=7,
    view_condition_dim=6,
    concat_view_embedding=False,
    adaln_view_embedding=True,
    enable_cross_view_attn=True,
    layer_mask=None,
    additional_concat_ch=16,
    additional_init_method="random_init",
    use_control_gate=False,
    postpone_checkpoint=False,
)

BIDIRECTIONAL_COSMOS_V2_2B_NET_MININET: LazyDict = L(BidirectionalCrossViewCosmosDiT)(
    max_img_h=240,
    max_img_w=240,
    max_frames=128,
    in_channels=16,
    out_channels=16,
    patch_spatial=2,
    patch_temporal=1,
    model_channels=2048,
    num_blocks=28,
    num_layers=28,
    num_heads=16,
    concat_padding_mask=True,
    pos_emb_cls="rope3d",
    pos_emb_learnable=True,
    pos_emb_interpolation="crop",
    use_adaln_lora=True,
    adaln_lora_dim=256,
    # atten_backend="minimal_a2a",
    extra_per_block_abs_pos_emb=False,
    rope_h_extrapolation_ratio=1.0,
    rope_w_extrapolation_ratio=1.0,
    rope_t_extrapolation_ratio=1.0,
    # fp32_timestep_modulation=True,
    # fp32_rope=True,
    timestep_scale=0.001,
    sac_config=SACConfig(mode="block_wise"),
    use_crossattn_projection=True,
    crossattn_proj_in_channels=100352,
    crossattn_emb_channels=1024,
    use_wan_fp32_strategy=True,
    n_cameras_emb=7,
    view_condition_dim=6,
    concat_view_embedding=False,
    adaln_view_embedding=True,
    enable_cross_view_attn=True,
    layer_mask=None,
    v_split_mode=True,
)


# Stage 1a — multi-view adaptation, view-embedding phase.
# Bidirectional backbone with learnable adaLN view embeddings enabled but
# *no* cross-view attention layers yet (`enable_cross_view_attn=False`). This
# is the first mid-training stage on top of Cosmos-Predict 2.5: it teaches the
# model the four/three unique camera intrinsics + motion before any cross-view
# coupling. `v_split_mode=False` keeps all views on each rank (context
# parallelism, if used, splits the temporal dim instead of the view dim), which
# avoids the "n_cameras divisible by cp_size" constraint for the 3-camera setup.
BIDIRECTIONAL_COSMOS_V2_2B_NET_MININET_VIEW_EMB: LazyDict = L(BidirectionalCrossViewCosmosDiT)(
    max_img_h=240,
    max_img_w=240,
    max_frames=128,
    in_channels=16,
    out_channels=16,
    patch_spatial=2,
    patch_temporal=1,
    model_channels=2048,
    num_blocks=28,
    num_layers=28,
    num_heads=16,
    concat_padding_mask=True,
    pos_emb_cls="rope3d",
    pos_emb_learnable=True,
    pos_emb_interpolation="crop",
    use_adaln_lora=True,
    adaln_lora_dim=256,
    extra_per_block_abs_pos_emb=False,
    rope_h_extrapolation_ratio=1.0,
    rope_w_extrapolation_ratio=1.0,
    rope_t_extrapolation_ratio=1.0,
    timestep_scale=0.001,
    sac_config=SACConfig(mode="block_wise"),
    use_crossattn_projection=True,
    crossattn_proj_in_channels=100352,
    crossattn_emb_channels=1024,
    use_wan_fp32_strategy=True,
    n_cameras_emb=7,
    view_condition_dim=6,
    concat_view_embedding=False,
    adaln_view_embedding=True,
    enable_cross_view_attn=False,
    layer_mask=None,
    v_split_mode=False,
)


# Stage 1b — multi-view adaptation, cross-view-attention phase.
# Same bidirectional backbone as 1a but with the cross-view attention layers
# switched on (`enable_cross_view_attn=True`) and wired with the 3-frontal
# camera topology. Each block gains a cross-view attention module (after
# self-attention, before cross-attention) whose output projection is
# zero-initialised (see BidirectionalCrossViewCosmosBlock.init_weights) so the
# layers are a no-op at the start and are learned on top of the 1a checkpoint.
# `v_split_mode=False` keeps all 3 views resident on each rank so cross-view
# attention sees every view (context parallelism, if any, splits the temporal
# dim). The view embedder / self-attention / MLP weights load directly from 1a.
BIDIRECTIONAL_COSMOS_V2_2B_NET_MININET_CROSSVIEW: LazyDict = L(BidirectionalCrossViewCosmosDiT)(
    max_img_h=240,
    max_img_w=240,
    max_frames=128,
    in_channels=16,
    out_channels=16,
    patch_spatial=2,
    patch_temporal=1,
    model_channels=2048,
    num_blocks=28,
    num_layers=28,
    num_heads=16,
    concat_padding_mask=True,
    pos_emb_cls="rope3d",
    pos_emb_learnable=True,
    pos_emb_interpolation="crop",
    use_adaln_lora=True,
    adaln_lora_dim=256,
    extra_per_block_abs_pos_emb=False,
    rope_h_extrapolation_ratio=1.0,
    rope_w_extrapolation_ratio=1.0,
    rope_t_extrapolation_ratio=1.0,
    timestep_scale=0.001,
    sac_config=SACConfig(mode="block_wise"),
    use_crossattn_projection=True,
    crossattn_proj_in_channels=100352,
    crossattn_emb_channels=1024,
    use_wan_fp32_strategy=True,
    n_cameras_emb=7,
    view_condition_dim=6,
    concat_view_embedding=False,
    adaln_view_embedding=True,
    enable_cross_view_attn=True,
    cross_view_attn_map_str=AV2_3FRONTAL_CROSS_VIEW_ATTN_MAP,
    camera_to_view_id=AV2_3FRONTAL_CAMERA_TO_VIEW_ID,
    layer_mask=None,
    v_split_mode=False,
)


# Stage 1c — world-scenario / HD-map control (bidirectional teacher).
# Cross-view backbone (as 1b) plus an HD-map concat control branch. The control
# branch is zero-initialised via `use_control_gate=True` (control_gate starts at
# 0) so, appended on top of the 1b weights, it is a no-op at init and learned
# during 1c. `additional_concat_ch=16` matches the VAE-encoded HD-map channels.
BIDIRECTIONAL_COSMOS_V2_2B_NET_MININET_CROSSVIEW_HDMAP: LazyDict = L(BidirectionalCrossViewCosmosDiTHDMapConcat)(
    max_img_h=240,
    max_img_w=240,
    max_frames=128,
    in_channels=16,
    out_channels=16,
    patch_spatial=2,
    patch_temporal=1,
    model_channels=2048,
    num_blocks=28,
    num_layers=28,
    num_heads=16,
    concat_padding_mask=True,
    pos_emb_cls="rope3d",
    pos_emb_learnable=True,
    pos_emb_interpolation="crop",
    use_adaln_lora=True,
    adaln_lora_dim=256,
    extra_per_block_abs_pos_emb=False,
    rope_h_extrapolation_ratio=1.0,
    rope_w_extrapolation_ratio=1.0,
    rope_t_extrapolation_ratio=1.0,
    timestep_scale=0.001,
    sac_config=SACConfig(mode="block_wise"),
    use_crossattn_projection=True,
    crossattn_proj_in_channels=100352,
    crossattn_emb_channels=1024,
    use_wan_fp32_strategy=True,
    n_cameras_emb=7,
    view_condition_dim=6,
    concat_view_embedding=False,
    adaln_view_embedding=True,
    enable_cross_view_attn=True,
    cross_view_attn_map_str=AV2_3FRONTAL_CROSS_VIEW_ATTN_MAP,
    camera_to_view_id=AV2_3FRONTAL_CAMERA_TO_VIEW_ID,
    layer_mask=None,
    v_split_mode=False,
    additional_concat_ch=16,
    additional_init_method="random_init",
    use_control_gate=True,
)


# starting from single view omni checkpoint and using temporal cross view attention
BIDIRECTIONAL_TEMPORAL_CROSSVIEW: LazyDict = L(BidirectionalCrossViewCosmosDiTHDMapConcat)(
    max_img_h=240,
    max_img_w=240,
    max_frames=128,
    in_channels=16,
    out_channels=16,
    patch_spatial=2,
    patch_temporal=1,
    model_channels=2048,
    num_blocks=28,
    num_layers=28,
    num_heads=16,
    concat_padding_mask=True,
    pos_emb_cls="rope3d",
    pos_emb_learnable=True,
    pos_emb_interpolation="crop",
    use_adaln_lora=True,
    adaln_lora_dim=256,
    extra_per_block_abs_pos_emb=False,
    rope_h_extrapolation_ratio=1.0,
    rope_w_extrapolation_ratio=1.0,
    rope_t_extrapolation_ratio=1.0,
    timestep_scale=0.001,
    sac_config=SACConfig(mode="block_wise"),
    use_crossattn_projection=True,
    crossattn_proj_in_channels=100352,
    crossattn_emb_channels=1024,
    use_wan_fp32_strategy=True,
    n_cameras_emb=7,
    view_condition_dim=6,
    concat_view_embedding=False,
    adaln_view_embedding=True,
    enable_cross_view_attn=True,
    cross_view_attn_map_str=AV2_3FRONTAL_CROSS_VIEW_ATTN_MAP,
    camera_to_view_id=AV2_3FRONTAL_CAMERA_TO_VIEW_ID,
    layer_mask=None,
    v_split_mode=False,
    additional_concat_ch=16,
    additional_init_method="random_init",
    use_control_gate=True,
    cross_view_past=8,
    cross_view_future=8
)


BIDIRECTIONAL_DUAL_TEMPORAL_CROSSVIEW: LazyDict = copy.deepcopy(BIDIRECTIONAL_TEMPORAL_CROSSVIEW)
BIDIRECTIONAL_DUAL_TEMPORAL_CROSSVIEW.cross_view_dual = True


# Stage 2a phase A — causal (autoregressive) student, no world-scenario control.
# Causal cross-view backbone (block-causal masking via Flex-Attention) with the
# 3-frontal cross-view topology. Initialised from the bidirectional stage-1b
# weights and converted to causal via Diffusion Forcing. No HD-map branch yet.
CAUSAL_COSMOS_V2_2B_NET_MININET_3FRONTAL: LazyDict = L(CausalCrossViewCosmosDiT)(
    max_img_h=240,
    max_img_w=240,
    max_frames=128,
    in_channels=16,
    out_channels=16,
    patch_spatial=2,
    patch_temporal=1,
    model_channels=2048,
    num_blocks=28,
    num_layers=28,
    num_heads=16,
    concat_padding_mask=True,
    pos_emb_cls="rope3d",
    pos_emb_learnable=True,
    pos_emb_interpolation="crop",
    use_adaln_lora=True,
    adaln_lora_dim=256,
    extra_per_block_abs_pos_emb=False,
    rope_h_extrapolation_ratio=1.0,
    rope_w_extrapolation_ratio=1.0,
    rope_t_extrapolation_ratio=1.0,
    sac_config=SACConfig(mode="block_wise"),
    use_crossattn_projection=True,
    crossattn_proj_in_channels=100352,
    crossattn_emb_channels=1024,
    use_wan_fp32_strategy=True,
    n_cameras_emb=7,
    view_condition_dim=6,
    concat_view_embedding=False,
    adaln_view_embedding=True,
    enable_cross_view_attn=True,
    cross_view_attn_map_str=AV2_3FRONTAL_CROSS_VIEW_ATTN_MAP,
    camera_to_view_id=AV2_3FRONTAL_CAMERA_TO_VIEW_ID,
    layer_mask=None,
    v_split_mode=False,
    postpone_checkpoint=False,
)


# Stage 2a phase B — causal student with the world-scenario / HD-map control
# branch added on top of phase A. Control branch zero-initialised via
# `use_control_gate=True`, consistent with the teacher (stage 1c).
CAUSAL_COSMOS_V2_2B_NET_MININET_HDMAP_3FRONTAL: LazyDict = L(CausalCrossViewCosmosDiTHDMapConcat)(
    max_img_h=240,
    max_img_w=240,
    max_frames=128,
    in_channels=16,
    out_channels=16,
    patch_spatial=2,
    patch_temporal=1,
    model_channels=2048,
    num_blocks=28,
    num_layers=28,
    num_heads=16,
    concat_padding_mask=True,
    pos_emb_cls="rope3d",
    pos_emb_learnable=True,
    pos_emb_interpolation="crop",
    use_adaln_lora=True,
    adaln_lora_dim=256,
    extra_per_block_abs_pos_emb=False,
    rope_h_extrapolation_ratio=1.0,
    rope_w_extrapolation_ratio=1.0,
    rope_t_extrapolation_ratio=1.0,
    sac_config=SACConfig(mode="block_wise"),
    use_crossattn_projection=True,
    crossattn_proj_in_channels=100352,
    crossattn_emb_channels=1024,
    use_wan_fp32_strategy=True,
    n_cameras_emb=7,
    view_condition_dim=6,
    concat_view_embedding=False,
    adaln_view_embedding=True,
    enable_cross_view_attn=True,
    cross_view_attn_map_str=AV2_3FRONTAL_CROSS_VIEW_ATTN_MAP,
    camera_to_view_id=AV2_3FRONTAL_CAMERA_TO_VIEW_ID,
    layer_mask=None,
    v_split_mode=False,
    additional_concat_ch=16,
    additional_init_method="random_init",
    use_control_gate=True,
    postpone_checkpoint=False,
)


def register_net():
    cs = ConfigStore.instance()
    cs.store(
        group="net", package="model.config.net", name="cosmos_v2_2b_causal_multiview", node=COSMOS_V2_2B_NET_MININET
    )
    cs.store(
        group="net",
        package="model.config.net",
        name="bidirectional_crossview_cosmos",
        node=BIDIRECTIONAL_COSMOS_V2_2B_NET_MININET,
    )
    cs.store(
        group="net",
        package="model.config.net",
        name="causal_crossview_cosmos_hdmap",
        node=COSMOS_V2_2B_NET_MININET_HDMAP,
    )
    # Stage 1a: bidirectional multi-view, view embeddings, no cross-view attn.
    cs.store(
        group="net",
        package="model.config.net",
        name="bidirectional_crossview_cosmos_view_emb",
        node=BIDIRECTIONAL_COSMOS_V2_2B_NET_MININET_VIEW_EMB,
    )
    # Stage 1b: bidirectional multi-view with cross-view attention (3-frontal).
    cs.store(
        group="net",
        package="model.config.net",
        name="bidirectional_crossview_cosmos_3frontal",
        node=BIDIRECTIONAL_COSMOS_V2_2B_NET_MININET_CROSSVIEW,
    )
    # Stage 1c: bidirectional multi-view + cross-view attn + HD-map control.
    cs.store(
        group="net",
        package="model.config.net",
        name="bidirectional_crossview_cosmos_hdmap_3frontal",
        node=BIDIRECTIONAL_COSMOS_V2_2B_NET_MININET_CROSSVIEW_HDMAP,
    )
    # Stage with a temporal cross-view window (3-frontal).
    cs.store(
        group="net",
        package="model.config.net",
        name="bidirectional_crossview_cosmos_hdmap_temporal_3frontal",
        node=BIDIRECTIONAL_TEMPORAL_CROSSVIEW,
    )
    # Per-frame cross-view and temporal cross-view side by side in every block (3-frontal).
    cs.store(
        group="net",
        package="model.config.net",
        name="bidirectional_crossview_cosmos_hdmap_dual_temporal_3frontal",
        node=BIDIRECTIONAL_DUAL_TEMPORAL_CROSSVIEW,
    )
    # Stage 2a phase A: causal multi-view student, no control (3-frontal).
    cs.store(
        group="net",
        package="model.config.net",
        name="causal_crossview_cosmos_3frontal",
        node=CAUSAL_COSMOS_V2_2B_NET_MININET_3FRONTAL,
    )
    # Stage 2a phase B: causal multi-view student + HD-map control (3-frontal).
    cs.store(
        group="net",
        package="model.config.net",
        name="causal_crossview_cosmos_hdmap_3frontal",
        node=CAUSAL_COSMOS_V2_2B_NET_MININET_HDMAP_3FRONTAL,
    )