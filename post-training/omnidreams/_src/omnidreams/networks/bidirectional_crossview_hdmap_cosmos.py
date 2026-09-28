# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bidirectional CrossView Cosmos DiT with an HD-map (world-scenario) control branch.

Bidirectional counterpart of ``CausalCrossViewCosmosDiTHDMapConcat``: the
world-scenario map control is injected by patch-embedding the (VAE-encoded)
HD-map/bbox channels and adding them to the video token embeddings right after
the main patch embedding. Following the paper, the control branch is
"initialized to zero" — enabled here via a zero-initialised ``control_gate``
so the branch is a no-op at the start of stage 1c and is learned on top of the
multi-view-adapted (stage 1b) weights.
"""

from typing import Optional

import torch
import torch.amp as amp
import torch.nn as nn
from einops import rearrange
from torch.distributed._composable.fsdp import fully_shard
from torchvision import transforms

from omnidreams._src.imaginaire.utils.context_parallel import cat_outputs_cp_with_grad, split_inputs_cp
from omnidreams._src.predict2.conditioner import DataType
from omnidreams._src.predict2.networks.minimal_v4_dit import PatchEmbed
from omnidreams._src.predict2_multiview.networks.multiview_cross_dit import VideoSize
from omnidreams._src.omnidreams.networks.bidirectional_crossview_cosmos import (
    BidirectionalCrossViewCosmosDiT,
)

# Same key as MinimalV1LVGDiTHdmapConcat: the hdmap branch keeps the legacy module name.
_LEGACY_HINT_KEY = "control_input_hdmap_bbox"


def _zero_init_module(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d, nn.Conv3d)):
            nn.init.zeros_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class BidirectionalCrossViewCosmosDiTHDMapConcat(BidirectionalCrossViewCosmosDiT):
    """Bidirectional multi-view DiT with a concat-based HD-map control branch."""

    def __init__(
        self,
        *args,
        additional_concat_ch: int = 16,
        additional_init_method: str = "random_init",
        use_control_gate: bool = True,
        hint_channels: dict[str, int] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        # hint_channels is the multi-hint form, e.g.
        # {"control_input_hdmap_bbox": 16, "control_input_static_recon": 16};
        # without it the hdmap branch is configured by additional_concat_ch as before.
        if hint_channels is None:
            hint_channels = {_LEGACY_HINT_KEY: additional_concat_ch} if additional_concat_ch else {}
        hint_channels = {k: v for k, v in dict(hint_channels).items() if v}
        additional_concat_ch = hint_channels.pop(_LEGACY_HINT_KEY, 0)

        self.additional_concat_ch = additional_concat_ch
        self.additional_init_method = additional_init_method
        self.use_control_gate = use_control_gate
        if self.additional_concat_ch is not None and self.additional_concat_ch != 0:
            self.additional_patch_embedding = PatchEmbed(
                spatial_patch_size=self.patch_spatial,
                temporal_patch_size=self.patch_temporal,
                in_channels=additional_concat_ch,
                out_channels=self.model_channels,
            )
            if use_control_gate:
                self.control_gate = nn.Parameter(torch.zeros(1), requires_grad=True)
            assert additional_init_method in ["random_init"], (
                f"additional_init_method must be 'random_init', got {additional_init_method}"
            )

        self.additional_hint_patch_embeddings = nn.ModuleDict(
            {
                hint_key: PatchEmbed(
                    spatial_patch_size=self.patch_spatial,
                    temporal_patch_size=self.patch_temporal,
                    in_channels=ch,
                    out_channels=self.model_channels,
                )
                for hint_key, ch in hint_channels.items()
            }
        )

        # The control branch modules are created after the parent's init_weights()
        # ran, so initialise them explicitly here.
        self._init_hint_branches()

    def init_weights(self) -> None:
        super().init_weights()
        self._init_hint_branches()

    def _init_hint_branches(self) -> None:
        # The parent's __init__ calls init_weights() before the branches exist.
        if not hasattr(self, "additional_hint_patch_embeddings"):
            return
        if self.additional_concat_ch != 0:
            self.additional_patch_embedding.init_weights()
            if self.use_control_gate:
                torch.nn.init.zeros_(self.control_gate)
        for embed in self.additional_hint_patch_embeddings.values():
            _zero_init_module(embed)

    def fully_shard(self, mesh, **fsdp_kwargs):
        super().fully_shard(mesh, **fsdp_kwargs)
        if hasattr(self, "additional_concat_ch") and self.additional_concat_ch != 0:
            fully_shard(self.additional_patch_embedding, mesh=mesh, reshard_after_forward=True, **fsdp_kwargs)
        for embed in self.additional_hint_patch_embeddings.values():
            fully_shard(embed, mesh=mesh, reshard_after_forward=True, **fsdp_kwargs)

    def forward(
        self,
        x_B_C_T_H_W: torch.Tensor,
        timesteps_B_T: torch.Tensor,
        crossattn_emb: torch.Tensor,
        condition_video_input_mask_B_C_T_H_W: torch.Tensor | None = None,
        fps: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        data_type: DataType | None = DataType.VIDEO,
        view_indices_B_T: torch.Tensor | None = None,
        control_input_hdmap_bbox: Optional[torch.Tensor] = None,
        control_input_static_recon: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        del kwargs
        extra_hints = {"control_input_static_recon": control_input_static_recon}

        if data_type == DataType.VIDEO:
            x_B_C_T_H_W = torch.cat([x_B_C_T_H_W, condition_video_input_mask_B_C_T_H_W.type_as(x_B_C_T_H_W)], dim=1)
        else:
            B, _, T, H, W = x_B_C_T_H_W.shape
            x_B_C_T_H_W = torch.cat(
                [
                    x_B_C_T_H_W,
                    torch.zeros((B, 1, T, H, W), dtype=x_B_C_T_H_W.dtype, device=x_B_C_T_H_W.device),
                ],
                dim=1,
            )

        timesteps_B_T = timesteps_B_T * self.timestep_scale

        if self.concat_padding_mask and padding_mask is not None:
            padding_mask = transforms.functional.resize(
                padding_mask, list(x_B_C_T_H_W.shape[-2:]), interpolation=transforms.InterpolationMode.NEAREST
            )
            x_B_C_T_H_W = torch.cat(
                [x_B_C_T_H_W, padding_mask.unsqueeze(1).repeat(1, 1, x_B_C_T_H_W.shape[2], 1, 1)], dim=1
            )

        x_B_C_T_H_W, n_cameras, view_indices_B_V = self._prepare_multiview_input(x_B_C_T_H_W, view_indices_B_T, fps)
        assert crossattn_emb.ndim == 3, f"crossattn_emb must be 3D, got {crossattn_emb.ndim}D"
        assert crossattn_emb.shape[0] == x_B_C_T_H_W.shape[0], (
            f"crossattn_emb batch size must match x batch size: {crossattn_emb.shape[0]} != {x_B_C_T_H_W.shape[0]}"
        )
        assert crossattn_emb.shape[1] % n_cameras == 0, (
            f"crossattn_emb length {crossattn_emb.shape[1]} is not divisible by n_cameras {n_cameras}"
        )

        x_B_T_H_W_D = self.x_embedder(x_B_C_T_H_W)

        # World-scenario map control branch: add the patch-embedded HD-map/bbox
        # channels to the video tokens. Zero-init (via control_gate) means this
        # contribution starts at zero and is learned during stage 1c.
        if self.additional_concat_ch != 0:
            assert control_input_hdmap_bbox is not None, (
                "control_input_hdmap_bbox must be provided if additional_concat_ch is not 0"
            )
            addition_x_B_T_H_W_D = self.additional_patch_embedding(control_input_hdmap_bbox)
            if self.use_control_gate:
                x_B_T_H_W_D = x_B_T_H_W_D + self.control_gate * addition_x_B_T_H_W_D
            else:
                x_B_T_H_W_D = x_B_T_H_W_D + addition_x_B_T_H_W_D

        for hint_key, embed in self.additional_hint_patch_embeddings.items():
            hint_value = extra_hints.get(hint_key)
            assert hint_value is not None, f"{hint_key} must be provided since it is a configured hint branch"
            x_B_T_H_W_D = x_B_T_H_W_D + embed(hint_value)

        x_B_V_T_H_W_D = rearrange(x_B_T_H_W_D, "b (v t) h w d -> b v t h w d", v=n_cameras)
        video_size = VideoSize(T=x_B_V_T_H_W_D.shape[2], H=x_B_V_T_H_W_D.shape[3], W=x_B_V_T_H_W_D.shape[4])

        pos_embedder = self.pos_embedder_options[f"n_cameras_{n_cameras}"]
        rope_freq_VT_H_W_D = pos_embedder.generate_embeddings(x_B_T_H_W_D.shape, fps=fps)
        rope_freq_V_L_1_1_D = rearrange(rope_freq_VT_H_W_D, "(v t) h w d -> v (t h w) 1 1 d", v=n_cameras)

        if self.extra_per_block_abs_pos_emb:
            extra_pos_embedder = self.extra_pos_embedders_options[f"n_cameras_{n_cameras}"]
            extra_pos_emb_B_T_H_W_D = extra_pos_embedder.generate_embeddings(x_B_T_H_W_D.shape, fps=fps)
            extra_pos_emb_B_V_L_D = rearrange(extra_pos_emb_B_T_H_W_D, "b (v t) h w d -> b v (t h w) d", v=n_cameras)
        else:
            extra_pos_emb_B_V_L_D = None

        with amp.autocast("cuda", enabled=self.use_wan_fp32_strategy, dtype=torch.float32):
            if timesteps_B_T.ndim == 1:
                timesteps_B_T = timesteps_B_T.unsqueeze(1)
            t_emb_B_T_D, adaln_lora_B_T_3D = self.t_embedder(timesteps_B_T)
            t_emb_B_T_D = self.t_embedding_norm(t_emb_B_T_D)

        if self.adaln_view_embedding:
            with amp.autocast("cuda", enabled=self.use_wan_fp32_strategy, dtype=torch.float32):
                view_embedding_B_V = self.adaln_view_embedder(view_indices_B_V)
                view_embedding_proj_B_V_9D = self.adaln_view_proj(view_embedding_B_V)
        else:
            view_embedding_proj_B_V_9D = None

        if self.use_crossattn_projection:
            crossattn_emb = self.crossattn_proj(crossattn_emb)

        x_B_V_L_D = rearrange(x_B_V_T_H_W_D, "b v t h w d -> b v (t h w) d")

        total_VT = n_cameras * video_size.T
        if t_emb_B_T_D.shape[1] == 1:
            t_emb_B_T_D = t_emb_B_T_D.repeat(1, total_VT, 1)
        elif t_emb_B_T_D.shape[1] == video_size.T and n_cameras > 1:
            t_emb_B_T_D = t_emb_B_T_D.repeat(1, n_cameras, 1)

        frame_seqlen_spatial = video_size.H * video_size.W
        t_emb_B_L_D = torch.repeat_interleave(t_emb_B_T_D, frame_seqlen_spatial, dim=1)
        t_emb_B_V_L_D = rearrange(t_emb_B_L_D, "b (v l) d -> b v l d", v=n_cameras)

        if adaln_lora_B_T_3D is not None:
            if adaln_lora_B_T_3D.shape[1] == 1:
                adaln_lora_B_T_3D = adaln_lora_B_T_3D.repeat(1, total_VT, 1)
            elif adaln_lora_B_T_3D.shape[1] == video_size.T and n_cameras > 1:
                adaln_lora_B_T_3D = adaln_lora_B_T_3D.repeat(1, n_cameras, 1)
            adaln_lora_B_L_3D = torch.repeat_interleave(adaln_lora_B_T_3D, frame_seqlen_spatial, dim=1)
            adaln_lora_B_V_L_3D = rearrange(adaln_lora_B_L_3D, "b (v l) d -> b v l d", v=n_cameras)
        else:
            adaln_lora_B_V_L_3D = None

        cp_enabled = self._is_context_parallel_enabled and self.cp_group is not None
        n_cameras_before_cp = n_cameras

        if cp_enabled and self.cp_group.size() > 1:
            if self.v_split_mode:
                assert n_cameras % self.cp_group.size() == 0, (
                    f"n_cameras {n_cameras} is not divisible by cp_group.size() {self.cp_group.size()}"
                )
                x_B_V_L_D = split_inputs_cp(x_B_V_L_D, seq_dim=1, cp_group=self.cp_group)
                t_emb_B_V_L_D = split_inputs_cp(t_emb_B_V_L_D, seq_dim=1, cp_group=self.cp_group)
                rope_freq_V_L_1_1_D = split_inputs_cp(rope_freq_V_L_1_1_D, seq_dim=0, cp_group=self.cp_group)
                n_cameras = n_cameras // self.cp_group.size()

                if adaln_lora_B_V_L_3D is not None:
                    adaln_lora_B_V_L_3D = split_inputs_cp(adaln_lora_B_V_L_3D, seq_dim=1, cp_group=self.cp_group)
                if view_embedding_proj_B_V_9D is not None:
                    view_embedding_proj_B_V_9D = split_inputs_cp(
                        view_embedding_proj_B_V_9D, seq_dim=1, cp_group=self.cp_group
                    )
                if extra_pos_emb_B_V_L_D is not None:
                    extra_pos_emb_B_V_L_D = split_inputs_cp(extra_pos_emb_B_V_L_D, seq_dim=1, cp_group=self.cp_group)

                view_indices_B_V = split_inputs_cp(view_indices_B_V, seq_dim=1, cp_group=self.cp_group)
                crossattn_emb = rearrange(crossattn_emb, "b (v l) d -> b v l d", v=n_cameras_before_cp)
                crossattn_emb = split_inputs_cp(crossattn_emb, seq_dim=1, cp_group=self.cp_group)
                crossattn_emb = rearrange(crossattn_emb, "b v l d -> b (v l) d")
            else:
                assert video_size.T % self.cp_group.size() == 0, (
                    f"video_size.T {video_size.T} is not divisible by cp_group.size() {self.cp_group.size()}"
                )
                x_B_V_L_D = split_inputs_cp(x_B_V_L_D, seq_dim=2, cp_group=self.cp_group)
                t_emb_B_V_L_D = split_inputs_cp(t_emb_B_V_L_D, seq_dim=2, cp_group=self.cp_group)
                rope_freq_V_L_1_1_D = split_inputs_cp(rope_freq_V_L_1_1_D, seq_dim=1, cp_group=self.cp_group)
                video_size = VideoSize(T=video_size.T // self.cp_group.size(), H=video_size.H, W=video_size.W)
                if adaln_lora_B_V_L_3D is not None:
                    adaln_lora_B_V_L_3D = split_inputs_cp(adaln_lora_B_V_L_3D, seq_dim=2, cp_group=self.cp_group)
                if extra_pos_emb_B_V_L_D is not None:
                    extra_pos_emb_B_V_L_D = split_inputs_cp(extra_pos_emb_B_V_L_D, seq_dim=2, cp_group=self.cp_group)

        cross_view_block_mask_cache = self.cross_view_block_mask_cache if self.v_split_mode else None
        if cross_view_block_mask_cache is not None:
            cross_view_block_mask_cache.clear()

        for block in self.blocks:
            x_B_V_L_D = block(
                x_B_V_L_D=x_B_V_L_D,
                emb_B_V_L_D=t_emb_B_V_L_D,
                crossattn_emb=crossattn_emb,
                view_indices_B_V=view_indices_B_V,
                sv_video_size=video_size,
                rope_emb_V_L_1_1_D=rope_freq_V_L_1_1_D,
                adaln_lora_B_V_L_3D=adaln_lora_B_V_L_3D,
                extra_per_block_pos_emb=extra_pos_emb_B_V_L_D,
                view_embedding_proj_B_V_9D=view_embedding_proj_B_V_9D,
                cross_view_block_mask_cache=cross_view_block_mask_cache,
            )

        if cp_enabled and self.cp_group is not None:
            if self.v_split_mode:
                x_B_V_L_D = cat_outputs_cp_with_grad(x_B_V_L_D, seq_dim=1, cp_group=self.cp_group)
                n_cameras = n_cameras_before_cp
            else:
                x_B_V_L_D = cat_outputs_cp_with_grad(x_B_V_L_D, seq_dim=2, cp_group=self.cp_group)

        x_BV_T_H_W_D = rearrange(x_B_V_L_D, "b v (t h w) d -> (b v) t h w d", h=video_size.H, w=video_size.W)
        t_emb_BV_T_D = rearrange(t_emb_B_T_D, "b (v l) d -> (b v) l d", v=n_cameras_before_cp)
        if adaln_lora_B_T_3D is not None:
            adaln_lora_BV_T_3D = rearrange(adaln_lora_B_T_3D, "b (v l) d -> (b v) l d", v=n_cameras_before_cp)
        else:
            adaln_lora_BV_T_3D = None

        x_BV_T_H_W_O = self.final_layer(x_BV_T_H_W_D, t_emb_BV_T_D, adaln_lora_B_T_3D=adaln_lora_BV_T_3D)
        x_BV_C_T_H_W = self.unpatchify(x_BV_T_H_W_O)
        x_B_C_VT_H_W = rearrange(x_BV_C_T_H_W, "(b v) c t h w -> b c (v t) h w", v=n_cameras_before_cp)
        return x_B_C_VT_H_W
