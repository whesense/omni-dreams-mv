"""
Temporal cross-view attention.

Drop-in replacement for `CrossViewAttention` (same forward signature): Q is frame t of view v, KV are the
neighbor views (from `cross_view_attn_map`) at frames t - past ... t + future, not only at frame t.

* Time position: learnable per-head logit bias `dt_bias[head, dt]`, dt = t_q - t_kv (tokens carry no time
  position otherwise; RoPE only lives inside self_attn). dt != 0 starts at `dt_bias_init`, so a checkpoint
  trained with per-frame cross-view attention starts close to its old behaviour.
* Context parallel with the sequence split along T (v_split_mode=False): KV are all-gathered along T with
  autograd, Q stays local and gets its global frame offset, so the window crosses rank boundaries.

Two backends with the same parameters (a checkpoint loads into either):
* `TemporalCrossViewAttention`: flex attention, one call over the view-first sequence idx = (v * T + t) * S + s,
  sparse BlockMask, bias through score_mod.
* `TemporalCrossViewAttentionTE`: Transformer Engine, like the production `CrossViewAttention`: one TE batch
  element per (b, v, t) query frame, its KV window is gathered explicitly, padding mask on the tail.

Written for the bidirectional teacher (1b/1c). The causal student would additionally need a KV cache for
`_forward_inference` and future=0.
"""

import math

import torch
import torch.distributed.nn.functional as dist_nn
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

from omnidreams._src.predict2.networks.minimal_v4_dit import Attention, VideoSize

_flex_attention = torch.compile(flex_attention, dynamic=False)


class _ContiguousGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        return grad.contiguous()


def gather_time_cp(t: torch.Tensor, cp_group) -> torch.Tensor:
    return torch.cat([_ContiguousGrad.apply(o) for o in dist_nn.all_gather(t, group=cp_group)], dim=2)


_BLOCK_MASK_CACHE: dict[tuple, BlockMask] = {}


def temporal_cross_view_block_mask(
    neighbor_allowed_V_V: torch.Tensor,
    T_q: int,
    T_kv: int,
    S: int,
    t_offset: int,
    past: int,
    future: int,
    compile_mask: bool = True,
) -> BlockMask:
    """neighbor_allowed_V_V[v_q, v_kv]: tensor positions. Q covers global frames [t_offset, t_offset + T_q)."""
    V = neighbor_allowed_V_V.shape[0]

    def mask_mod(b, h, q_idx, kv_idx):
        v_q, v_kv = q_idx // (T_q * S), kv_idx // (T_kv * S)
        t_q = (q_idx // S) % T_q + t_offset
        t_kv = (kv_idx // S) % T_kv
        dt = t_q - t_kv
        return neighbor_allowed_V_V[v_q, v_kv] & (dt <= past) & (-dt <= future)

    return create_block_mask(
        mask_mod,
        B=None,
        H=None,
        Q_LEN=V * T_q * S,
        KV_LEN=V * T_kv * S,
        device=neighbor_allowed_V_V.device,
        _compile=compile_mask,
    )


class TemporalCrossViewAttention(Attention):
    def __init__(
        self,
        *args,
        cross_view_attn_map: dict[int, list[int]],
        past: int = 2,
        future: int = 2,
        dt_bias_init: float = 0.0,
        kernel_options: dict | None = None,
        **kwargs,
    ) -> None:
        kwargs["backend"] = "torch-flex"
        super().__init__(*args, **kwargs)
        assert not self.is_selfattn, "TemporalCrossViewAttention needs context_dim (pass x_dim), like CrossViewAttention"
        self.cross_view_attn_map = cross_view_attn_map
        self.past, self.future = past, future
        self.dt_bias_init = dt_bias_init
        self.kernel_options = kernel_options
        self.dt_bias = nn.Parameter(torch.empty(self.n_heads, past + future + 1))
        self._reset_dt_bias()
        self.cp_group = None

    def _reset_dt_bias(self) -> None:
        with torch.no_grad():
            self.dt_bias.fill_(self.dt_bias_init)
            self.dt_bias[:, self.future].zero_()

    def init_weights(self) -> None:
        super().init_weights()
        self._reset_dt_bias()

    def set_context_parallel_group(self, process_group, ranks, stream, cp_comm_type: str = "p2p") -> None:
        self.cp_group = process_group if ranks is not None and len(ranks) > 1 else None

    def _neighbor_allowed(self, view_indices_V: list[int], device) -> torch.Tensor:
        allowed = torch.zeros(len(view_indices_V), len(view_indices_V), dtype=torch.bool)
        for i, view_q in enumerate(view_indices_V):
            neighbors = self.cross_view_attn_map.get(view_q, [])
            for j, view_kv in enumerate(view_indices_V):
                allowed[i, j] = view_kv in neighbors
        return allowed.to(device)

    def forward(self, x: torch.Tensor, view_indices_B_V: torch.Tensor, sv_video_size: VideoSize) -> torch.Tensor:
        """
        x: (B, V, L, D), L = T_local * H * W (T_local = T / cp_size when CP splits along T)
        view_indices_B_V: (B, V)
        sv_video_size: (T, H, W); only H and W are used, T is taken from L
        """
        _, _, L, _ = x.shape
        S = sv_video_size.H * sv_video_size.W
        assert L % S == 0, f"L={L} is not a multiple of H*W={S}"

        q = self.q_norm(rearrange(self.q_proj(x), "b v (t s) (h d) -> b v t s h d", s=S, h=self.n_heads))
        k = self.k_norm(rearrange(self.k_proj(x), "b v (t s) (h d) -> b v t s h d", s=S, h=self.n_heads))
        v = rearrange(self.v_proj(x), "b v (t s) (h d) -> b v t s h d", s=S, h=self.n_heads)

        t_offset = 0
        if self.cp_group is not None:
            # gather along T with gradients (reduce-scatter in backward), K/V from every rank reach local Q
            t_offset = self.cp_group.rank() * q.shape[2]
            k, v = gather_time_cp(k, self.cp_group), gather_time_cp(v, self.cp_group)

        out = self._attend(q, k, v, view_indices_B_V, t_offset)
        return self.output_dropout(self.output_proj(out))

    def _attend(self, q, k, v, view_indices_B_V: torch.Tensor, t_offset: int) -> torch.Tensor:
        """q: (B, V, T_q, S, h, d) global frames [t_offset, t_offset + T_q); k, v: (B, V, T_kv, S, h, d).

        Returns (B, V, T_q * S, h * d).
        """
        V, T_q, S = q.shape[1:4]
        T_kv = k.shape[2]
        assert torch.equal(view_indices_B_V, view_indices_B_V[:1].expand_as(view_indices_B_V)), (
            "one block mask per forward: all samples must have the same view order"
        )
        view_indices_V = view_indices_B_V[0].tolist()

        key = (q.device, tuple(view_indices_V), T_q, T_kv, S, t_offset, self.past, self.future)
        if key not in _BLOCK_MASK_CACHE:
            _BLOCK_MASK_CACHE[key] = temporal_cross_view_block_mask(
                self._neighbor_allowed(view_indices_V, q.device),
                T_q, T_kv, S, t_offset, self.past, self.future,
            )
        block_mask = _BLOCK_MASK_CACHE[key]

        dt_bias, future, n_dt = self.dt_bias, self.future, self.dt_bias.shape[1]

        def score_mod(score, b, h, q_idx, kv_idx):
            dt = (q_idx // S) % T_q + t_offset - (kv_idx // S) % T_kv
            return score + dt_bias[h, (dt + future).clamp(0, n_dt - 1)]

        q, k, v = (rearrange(t, "b v t s h d -> b h (v t s) d") for t in (q, k, v))
        out = _flex_attention(q, k, v, score_mod=score_mod, block_mask=block_mask, kernel_options=self.kernel_options)
        return rearrange(out, "b h (v l) d -> b v l (h d)", v=V)


class TemporalCrossViewAttentionTE(TemporalCrossViewAttention):
    EXTRA = 8  # smallest channel pad TE / flash-attn accept (head_dim % 8 == 0)

    def __init__(self, *args, frames_per_chunk: int = 2, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from transformer_engine.pytorch.attention import DotProductAttention

        # K/V windows are materialised per query frame (~0.45 GB per frame at 720p, 3 views, window 5):
        # process that many query frames at a time. Under CP=8 a rank holds 3 frames -> one chunk.
        self.frames_per_chunk = frames_per_chunk

        self.attn_op = DotProductAttention(
            self.n_heads,
            self.head_dim + self.EXTRA,
            num_gqa_groups=self.n_heads,
            attention_dropout=0,
            qkv_format="bshd",
            attn_mask_type="padding",
            attention_type="cross",
            softmax_scale=1.0 / math.sqrt(self.head_dim),  # not 1/sqrt(d + EXTRA)
        )

        self._neighbor_ids: dict[torch.device, torch.Tensor] = {}

    def _neighbor_table(self, device: torch.device) -> torch.Tensor:
        """neighbor_ids[view_id] = neighbour view ids, padded with -1."""
        if device not in self._neighbor_ids:
            cv_map = self.cross_view_attn_map
            n_ids = max([*cv_map, *(n for ns in cv_map.values() for n in ns)]) + 1
            table = torch.full((n_ids, max(len(ns) for ns in cv_map.values())), -1, dtype=torch.long)
            for view_id, neighbors in cv_map.items():
                table[view_id, : len(neighbors)] = torch.tensor(neighbors, dtype=torch.long)
            self._neighbor_ids[device] = table.to(device)
        return self._neighbor_ids[device]

    def _attend(self, q, k, v, view_indices_B_V: torch.Tensor, t_offset: int) -> torch.Tensor:
        # every query frame attends independently, so chunks over T_q give exactly the same result
        n = self.frames_per_chunk
        # pad K/V to d + EXTRA once here, so the window gather below is the only big copy per chunk
        k, v = F.pad(k, (0, self.EXTRA)), F.pad(v, (0, self.EXTRA))
        return torch.cat(
            [
                self._attend_chunk(q[:, :, a : a + n], k, v, view_indices_B_V, t_offset + a)
                for a in range(0, q.shape[2], n)
            ],
            dim=2,
        )

    def _attend_chunk(self, q, k, v, view_indices_B_V: torch.Tensor, t_offset: int) -> torch.Tensor:
        B, V, T_q, S, n_h, d = q.shape
        T_kv = k.shape[2]
        dev = q.device

        # 1. tensor position (0..V-1) of every neighbor of every view in this sample, -1 if absent: [B, V, N]
        ids = view_indices_B_V.long()
        table = self._neighbor_table(dev)
        known = ids < table.shape[0]
        nbr_ids = torch.where(known[..., None], table[ids.clamp(max=table.shape[0] - 1)], -1)
        match = (nbr_ids[..., None] == ids[:, None, None, :]) & (nbr_ids[..., None] >= 0)  # [B, V, N, V]
        nbr_pos = torch.where(match.any(-1), match.int().argmax(-1), -1)
        N = nbr_pos.shape[-1]

        # 2. window of every query frame: slot column c <-> dt = c - future, key frame t_kv = t_q - dt: [T_q, W]
        dts = torch.arange(-self.future, self.past + 1, device=dev)
        W = dts.numel()
        t_q = t_offset + torch.arange(T_q, device=dev)
        t_kv = t_q[:, None] - dts[None, :]
        t_ok = (t_kv >= 0) & (t_kv < T_kv)

        # 3. slots (neighbor, dt) of every query frame, valid ones moved to the front: [B, V, T_q, M]
        shape = (B, V, T_q, N, W)
        valid = ((nbr_pos >= 0)[:, :, None, :, None] & t_ok[None, None, :, None, :]).flatten(-2)
        order = torch.argsort((~valid).int(), dim=-1, stable=True)
        n_valid = valid.sum(-1)  # [B, V, T_q]
        slot_view = nbr_pos[:, :, None, :, None].expand(shape).flatten(-2).gather(-1, order).clamp(min=0)
        slot_t = t_kv[None, None, :, None, :].expand(shape).flatten(-2).gather(-1, order).clamp(0, T_kv - 1)
        slot_c = torch.arange(W, device=dev).expand(shape).flatten(-2).gather(-1, order)
        M = N * W

        # 4. gather each window's K/V, already padded to d + EXTRA by _attend: [B, V, T_q, M, S, h, d + EXTRA]
        b_idx = torch.arange(B, device=dev)[:, None, None, None]
        k_win = k[b_idx, slot_view, slot_t]
        v_win = v[b_idx, slot_view, slot_t]  # its extra channels stay zero

        # 5. dt_bias through the extra channels (see class docstring), written into the fresh gather in place
        q = F.pad(q, (0, self.EXTRA))
        q[..., d] = 1.0
        k_bias = self.dt_bias.t()[slot_c] * math.sqrt(d)  # [B, V, T_q, M, h]
        k_win[..., d] = k_bias.to(k_win.dtype)[:, :, :, :, None]  # broadcast over the S tokens of a slot

        # 6. TE: batch = (b v t), q_len = S, kv_len = M * S; mask True = dropped
        q = rearrange(q, "b v t s h d -> (b v t) s h d")
        k_win = rearrange(k_win, "b v t m s h d -> (b v t) (m s) h d")
        v_win = rearrange(v_win, "b v t m s h d -> (b v t) (m s) h d")
        kv_len = (n_valid.clamp(min=1) * S).flatten()
        mask_kv = torch.arange(M * S, device=dev)[None, :] >= kv_len[:, None]
        mask_q = torch.zeros(B * V * T_q, S, dtype=torch.bool, device=dev)
        out = self.attn_op(q, k_win, v_win, attention_mask=(mask_q[:, None, None], mask_kv[:, None, None]))

        out = out.view(B, V, T_q, S, n_h, d + self.EXTRA)[..., :d]
        out = out * (n_valid > 0)[..., None, None, None].to(out.dtype)
        return rearrange(out, "b v t s h d -> b v (t s) (h d)")
        