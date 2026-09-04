# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from typing import List, Optional, Tuple

import torch
import torch.amp as amp
from einops import rearrange
from torch import nn
from torch.distributed._composable.fsdp import fully_shard

from omnidreams._src.imaginaire.utils import log
from omnidreams._src.predict2.conditioner import DataType
from omnidreams._src.predict2.networks.minimal_v4_dit import MiniTrainDIT, PatchEmbed
from omnidreams._src.omnidreams.utils.hint_scale import hint_log_due, log_hint_ratios, tensor_norm

# See causal_cosmos_hdmap.py: the legacy hdmap branch keeps the module name
# `additional_patch_embedding` (checkpoint-key compatible); every other hint
# modality is a separate, *always zero-initialised* branch under
# `additional_hint_patch_embeddings[<key>]` (ControlNet zero-conv) so it starts
# as a strict no-op on a model resumed from an hdmap-only checkpoint.
_LEGACY_HINT_KEY = "control_input_hdmap_bbox"


class MinimalV1LVGDiTHdmapConcat(MiniTrainDIT):
    def __init__(
        self,
        *args,
        timestep_scale: float = 1.0,
        hint_channels: dict[str, int] | None = None,
        additional_concat_ch: int = None,
        additional_init_method: str = "random_init",
        hint_log_every: int = 0,
        **kwargs,
    ):
        assert "in_channels" in kwargs, "in_channels must be provided"
        kwargs["in_channels"] += 1  # Add 1 for the condition mask
        self.timestep_scale = timestep_scale
        # >0 logs ||hint||/||x|| every N training forwards (hint_log_due/log_hint_ratios).
        # 0 (default) is silent, so existing experiments are unchanged.
        self.hint_log_every = hint_log_every

        # remove num_layers from kwargs
        if "num_layers" in kwargs:
            del kwargs["num_layers"]

        super().__init__(*args, **kwargs)

        # Back-compat: single-hint callers configure via additional_concat_ch
        # (keeps existing hdmap-only experiment configs unchanged).
        if hint_channels is None:
            hint_channels = {_LEGACY_HINT_KEY: additional_concat_ch} if additional_concat_ch else {}
        hint_channels = {k: v for k, v in hint_channels.items() if v}
        hdmap_ch = hint_channels.pop(_LEGACY_HINT_KEY, 0)
        self.extra_hint_channels = dict(hint_channels)

        self.additional_concat_ch = hdmap_ch  # back-compat attr (hdmap ch width)
        self.additional_init_method = additional_init_method
        if hdmap_ch:
            assert additional_init_method in ("random_init", "zero_init"), (
                "only support random_init or zero_init for additional_concat_ch"
            )
            self.additional_patch_embedding = PatchEmbed(
                spatial_patch_size=self.patch_spatial,
                temporal_patch_size=self.patch_temporal,
                in_channels=hdmap_ch,
                out_channels=self.model_channels,
            )

        # Extra hint branches: always zero-initialised (ControlNet zero-conv).
        self.additional_hint_patch_embeddings = nn.ModuleDict(
            {
                hint_key: PatchEmbed(
                    spatial_patch_size=self.patch_spatial,
                    temporal_patch_size=self.patch_temporal,
                    in_channels=ch,
                    out_channels=self.model_channels,
                )
                for hint_key, ch in self.extra_hint_channels.items()
            }
        )

        # ControlNet-style conditioning scale, per hint key, applied in
        # _add_hint_embeddings. Deliberately a plain dict of Python floats and NOT
        # an nn.Parameter/buffer: nothing enters the checkpoint, nothing is
        # trained, and an unset key (the default) leaves the forward pass
        # bit-identical. It exists so inference can turn one hint's contribution
        # up or down on an already-trained model — see run_jobs/infer_e5_scale.sh.
        #
        # Python floats are weak-typed in torch, so `scale * emb` on a bf16
        # embedding stays bf16. A float32 *tensor* scalar here would promote it
        # and re-trip the dtype mismatch documented in forward() below.
        self.hint_scales: dict[str, float] = {}

        self._init_additional_patch_embeddings()

    def init_weights(self):
        super().init_weights()
        self._init_additional_patch_embeddings()

    def _init_additional_patch_embeddings(self) -> None:
        # hasattr guard: MiniTrainDIT.__init__ calls self.init_weights()
        # before this subclass's __init__ has created the modules below — that
        # first, premature call must no-op rather than AttributeError.
        if not hasattr(self, "additional_hint_patch_embeddings"):
            return
        if getattr(self, "additional_patch_embedding", None) is not None:
            if self.additional_init_method == "random_init":
                self.additional_patch_embedding.init_weights()
            else:  # zero_init
                self._zero_init_module(self.additional_patch_embedding)
        for embed in self.additional_hint_patch_embeddings.values():
            self._zero_init_module(embed)

    @staticmethod
    def _zero_init_module(module: nn.Module) -> None:
        """Zero initialize a patch-embedding branch's weights."""
        for m in module.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d, nn.Conv3d)):
                nn.init.zeros_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _zero_init_additional_patch_embedding(self) -> None:
        if getattr(self, "additional_patch_embedding", None) is not None:
            self._zero_init_module(self.additional_patch_embedding)

    def _add_hint_embeddings(
        self,
        x_B_T_H_W_D: torch.Tensor,
        control_input_hdmap_bbox: Optional[torch.Tensor],
        control_input_static_recon: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Sum in the hdmap branch, then each zero-init extra hint branch."""
        hint_values = {
            "control_input_hdmap_bbox": control_input_hdmap_bbox,
            "control_input_static_recon": control_input_static_recon,
        }
        # Each branch is summed in and released before the next is computed; only the
        # (scalar) norms are kept, so the diagnostic costs no extra activation memory.
        # Norms are taken before scaling: this reads what the branch actually learned,
        # which a sweep's inference-only scale would otherwise disguise.
        log_due = hint_log_due(self)
        hint_norms: dict[str, float] = {}
        x_norm = tensor_norm(x_B_T_H_W_D) if log_due else 0.0

        if getattr(self, "additional_patch_embedding", None) is not None:
            hint_value = hint_values["control_input_hdmap_bbox"]
            assert hint_value is not None, "control_input_hdmap_bbox must be provided when the hdmap branch is enabled"
            hint_emb = self.additional_patch_embedding(hint_value)
            if log_due:
                hint_norms[_LEGACY_HINT_KEY] = tensor_norm(hint_emb)
            x_B_T_H_W_D = self._add_scaled_hint(x_B_T_H_W_D, _LEGACY_HINT_KEY, hint_emb)
        for hint_key, embed in self.additional_hint_patch_embeddings.items():
            hint_value = hint_values.get(hint_key)
            assert hint_value is not None, f"{hint_key} must be provided since it is a configured hint branch"
            hint_emb = embed(hint_value)
            if log_due:
                hint_norms[hint_key] = tensor_norm(hint_emb)
            x_B_T_H_W_D = self._add_scaled_hint(x_B_T_H_W_D, hint_key, hint_emb)

        if log_due:
            log_hint_ratios(self, x_norm, hint_norms)
        return x_B_T_H_W_D

    def _add_scaled_hint(self, x_B_T_H_W_D: torch.Tensor, hint_key: str, hint_emb: torch.Tensor) -> torch.Tensor:
        """x + scale * hint_emb, skipping the multiply entirely at the 1.0 default."""
        scale = getattr(self, "hint_scales", {}).get(hint_key, 1.0)
        if scale == 1.0:
            return x_B_T_H_W_D + hint_emb
        return x_B_T_H_W_D + scale * hint_emb

    def forward(
        self,
        x_B_C_T_H_W: torch.Tensor,
        timesteps_B_T: torch.Tensor,
        crossattn_emb: torch.Tensor,
        condition_video_input_mask_B_C_T_H_W: Optional[torch.Tensor] = None,
        fps: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        data_type: Optional[DataType] = DataType.VIDEO,
        intermediate_feature_ids: Optional[List[int]] = None,
        img_context_emb: Optional[torch.Tensor] = None,
        control_input_hdmap_bbox: Optional[torch.Tensor] = None,
        control_input_static_recon: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor | List[torch.Tensor] | Tuple[torch.Tensor, List[torch.Tensor]]:
        del kwargs

        # Align every tensor that gets concatenated into / summed onto the patch-embed
        # input with the embedder's own compute dtype. `prepare_embedded_sequence`
        # (minimal_v4_dit.py) concatenates `padding_mask` *without* a `.type_as()`, and
        # `padding_mask` arrives as float32 straight from the dataset
        # (local_multiview.py: torch.zeros(..., dtype=torch.float32); the conditioner's
        # ReMapkey for it is declared `dtype=None`, i.e. a no-op cast). torch.cat then
        # silently type-promotes the bf16 x to float32, and x_embedder's bf16 Linear
        # raises "mat1 and mat2 must have the same dtype: float != BFloat16".
        # Callers that pre-cast the whole data batch to model dtype (inference_i2v.py /
        # visualize_val.py via to_with_skip_tensor) never hit this; callers that only
        # move the batch to device (PairedHintValViz) do.
        _dt = self.x_embedder.proj[1].weight.dtype
        x_B_C_T_H_W = x_B_C_T_H_W.to(_dt)
        if padding_mask is not None:
            padding_mask = padding_mask.to(_dt)
        if control_input_hdmap_bbox is not None:
            control_input_hdmap_bbox = control_input_hdmap_bbox.to(_dt)
        if control_input_static_recon is not None:
            control_input_static_recon = control_input_static_recon.to(_dt)

        if data_type == DataType.VIDEO:
            x_B_C_T_H_W = torch.cat([x_B_C_T_H_W, condition_video_input_mask_B_C_T_H_W.type_as(x_B_C_T_H_W)], dim=1)
        else:
            B, _, T, H, W = x_B_C_T_H_W.shape
            x_B_C_T_H_W = torch.cat(
                [x_B_C_T_H_W, torch.zeros((B, 1, T, H, W), dtype=x_B_C_T_H_W.dtype, device=x_B_C_T_H_W.device)], dim=1
            )

        ##
        timesteps_B_T = timesteps_B_T * self.timestep_scale
        ##

        x_B_T_H_W_D, rope_emb_L_1_1_D, extra_pos_emb_B_T_H_W_D_or_T_H_W_B_D = self.prepare_embedded_sequence(
            x_B_C_T_H_W,
            fps=fps,
            padding_mask=padding_mask,
        )

        x_B_T_H_W_D = self._add_hint_embeddings(x_B_T_H_W_D, control_input_hdmap_bbox, control_input_static_recon)

        if self.use_crossattn_projection:
            crossattn_emb = self.crossattn_proj(crossattn_emb)

        if img_context_emb is not None:
            assert self.extra_image_context_dim is not None, (
                "extra_image_context_dim must be set if img_context_emb is provided"
            )
            img_context_emb = self.img_context_proj(img_context_emb)
            context_input = (crossattn_emb, img_context_emb)
        else:
            context_input = crossattn_emb

        with amp.autocast("cuda", enabled=self.use_wan_fp32_strategy, dtype=torch.float32):
            if timesteps_B_T.ndim == 1:
                timesteps_B_T = timesteps_B_T.unsqueeze(1)
            t_embedding_B_T_D, adaln_lora_B_T_3D = self.t_embedder(timesteps_B_T)
            t_embedding_B_T_D = self.t_embedding_norm(t_embedding_B_T_D)

        # for logging purpose
        affline_scale_log_info = {}
        affline_scale_log_info["t_embedding_B_T_D"] = t_embedding_B_T_D.detach()
        self.affline_scale_log_info = affline_scale_log_info
        self.affline_emb = t_embedding_B_T_D
        self.crossattn_emb = crossattn_emb

        if extra_pos_emb_B_T_H_W_D_or_T_H_W_B_D is not None:
            assert x_B_T_H_W_D.shape == extra_pos_emb_B_T_H_W_D_or_T_H_W_B_D.shape, (
                f"{x_B_T_H_W_D.shape} != {extra_pos_emb_B_T_H_W_D_or_T_H_W_B_D.shape}"
            )

        B, T, H, W, D = x_B_T_H_W_D.shape
        # x_B_THW_D = rearrange(x_B_T_H_W_D, "b t h w d -> b (t h w) d")

        intermediate_features_outputs = []
        for i, block in enumerate(self.blocks):
            x_B_T_H_W_D = block(
                x_B_T_H_W_D,
                t_embedding_B_T_D,
                context_input,
                rope_emb_L_1_1_D=rope_emb_L_1_1_D,
                adaln_lora_B_T_3D=adaln_lora_B_T_3D,
                extra_per_block_pos_emb=extra_pos_emb_B_T_H_W_D_or_T_H_W_B_D,
            )
            if intermediate_feature_ids and i in intermediate_feature_ids:
                x_reshaped_for_disc = rearrange(x_B_T_H_W_D, "b tp hp wp d -> b (tp hp wp) d")
                intermediate_features_outputs.append(x_reshaped_for_disc)

        # x_B_T_H_W_D = rearrange(x_B_THW_D, "b (t h w) d -> b t h w d", t=T, h=H, w=W)
        # O = out_channels * spatial_patch_size * spatial_patch_size * temporal_patch_size
        x_B_T_H_W_O = self.final_layer(x_B_T_H_W_D, t_embedding_B_T_D, adaln_lora_B_T_3D=adaln_lora_B_T_3D)
        x_B_C_Tt_Hp_Wp = self.unpatchify(x_B_T_H_W_O)
        if intermediate_feature_ids:
            if len(intermediate_features_outputs) != len(intermediate_feature_ids):
                log.warning(
                    f"Collected {len(intermediate_features_outputs)} intermediate features, "
                    f"but expected {len(intermediate_feature_ids)}. "
                    f"Requested IDs: {intermediate_feature_ids}"
                )
            return x_B_C_Tt_Hp_Wp, intermediate_features_outputs

        return x_B_C_Tt_Hp_Wp

    def fully_shard(self, mesh, **fsdp_kwargs) -> None:
        for i, block in enumerate(self.blocks):
            reshard_after_forward = i < len(self.blocks) - 1
            fully_shard(block, mesh=mesh, reshard_after_forward=reshard_after_forward, **fsdp_kwargs)


        fully_shard(self.final_layer, mesh=mesh, reshard_after_forward=True, **fsdp_kwargs)
        if self.extra_per_block_abs_pos_emb:
            fully_shard(self.extra_pos_embedder, mesh=mesh, reshard_after_forward=True, **fsdp_kwargs)
        fully_shard(self.t_embedder, mesh=mesh, reshard_after_forward=False, **fsdp_kwargs)
        if self.extra_image_context_dim is not None:
            fully_shard(self.img_context_proj, mesh=mesh, reshard_after_forward=False, **fsdp_kwargs)

        if getattr(self, "additional_patch_embedding", None) is not None:
            fully_shard(self.additional_patch_embedding, mesh=mesh, reshard_after_forward=True, **fsdp_kwargs)
        for embed in self.additional_hint_patch_embeddings.values():
            fully_shard(embed, mesh=mesh, reshard_after_forward=True, **fsdp_kwargs)
