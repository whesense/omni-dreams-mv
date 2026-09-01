# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Compose a row of labeled video panels into one captioned strip.

Used by both the standalone ``samples/post-training/visualize_val.py`` and the
in-training ``PairedHintValViz`` callback so the GT / HD-map / static-recon /
generated comparison videos are self-describing (which panel is which, and
which scene) without an external legend.
"""

from __future__ import annotations

import textwrap

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

_BG = (18, 18, 18)
_FG = (238, 238, 238)
_SEP = (90, 90, 90)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    # Pillow >= 10.1 scales the bundled bitmap font via size=; older falls back
    # to the fixed ~10px default (still legible, just small).
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover - very old Pillow
        return ImageFont.load_default()


def _text_strip(width: int, height: int, lines: list[str], font_size: int) -> np.ndarray:
    """A [height, width, 3] uint8 RGB strip with ``lines`` centered."""
    img = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(img)
    font = _font(font_size)
    line_h = font_size + 4
    total_h = line_h * len(lines)
    y = max(0, (height - total_h) // 2)
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        tw = bbox[2] - bbox[0]
        draw.text((max(0, (width - tw) // 2), y), line, font=font, fill=_FG)
        y += line_h
    return np.array(img, dtype=np.uint8)  # np.array (not asarray) => writeable copy


def _to_c_t_h_w_01(panel: torch.Tensor, in01: bool) -> torch.Tensor:
    """Normalize a panel to float [C, T, H, W] in [0, 1]."""
    p = panel.detach().float().cpu()
    if p.ndim == 5:  # B C T H W -> take first sample
        p = p[0]
    assert p.ndim == 4, f"panel must be [C,T,H,W] or [B,C,T,H,W], got {tuple(panel.shape)}"
    if p.shape[0] not in (1, 3):  # T C H W -> C T H W
        p = p.permute(1, 0, 2, 3)
    if p.shape[0] == 1:
        p = p.repeat(3, 1, 1, 1)
    if not in01:
        p = (p + 1.0) / 2.0
    return p.clamp(0.0, 1.0)


def label_and_stack_panels(
    panels: list[torch.Tensor],
    labels: list[str],
    scene_caption: str = "",
    *,
    in01: bool = False,
    panel_width: int | None = None,
    header_h: int = 30,
    header_font: int = 20,
    caption_font: int = 18,
    separator: int = 2,
) -> torch.Tensor:
    """Row of labeled panels + a full-width scene caption bar.

    Args:
        panels: one tensor per panel, each ``[C, T, H, W]`` or ``[B, C, T, H, W]``.
            Panels are matched to the first panel's ``(T, H, W)`` (temporal crop
            to the shortest, bilinear resize in space) so mismatches degrade
            gracefully instead of raising.
        labels: one short string per panel (drawn in a header bar above it).
        scene_caption: drawn (wrapped) in a bar under the whole row; skipped if "".
        in01: True if panel values are already in [0, 1] (else assumed [-1, 1]).
        panel_width: if set, every panel is bilinear-resized to this width
            (aspect-preserving) before stacking — use it to keep a many-panel row
            under the H.264 max frame width (~4096 px). None keeps native width.

    Returns:
        ``[C=3, T, H_total, W_total]`` float tensor in [0, 1], ready for
        ``save_img_or_video``.
    """
    assert len(panels) == len(labels), "need one label per panel"
    assert panels, "no panels"

    ref = _to_c_t_h_w_01(panels[0], in01)
    if panel_width is not None:
        pw = panel_width - (panel_width % 2)  # h.264 needs even dims
        if ref.shape[3] != pw:
            new_h = max(2, round(ref.shape[2] * pw / ref.shape[3]))
            new_h -= new_h % 2
            ref = F.interpolate(ref, size=(new_h, pw), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
    _, t_ref, h_ref, w_ref = ref.shape

    norm_panels = [ref]
    for p in panels[1:]:
        q = _to_c_t_h_w_01(p, in01)
        if q.shape[1] != t_ref:
            t = min(q.shape[1], t_ref)
            q = q[:, :t]
            if t < t_ref:  # pad by repeating the last frame
                q = torch.cat([q, q[:, -1:].repeat(1, t_ref - t, 1, 1)], dim=1)
        if q.shape[2:] != (h_ref, w_ref):
            q = F.interpolate(q, size=(h_ref, w_ref), mode="bilinear", align_corners=False)
        norm_panels.append(q.clamp(0.0, 1.0))

    sep_col = torch.full((3, t_ref, h_ref + header_h, separator), _SEP[0] / 255.0)

    columns: list[torch.Tensor] = []
    for i, (panel, label) in enumerate(zip(norm_panels, labels)):
        header = _text_strip(w_ref, header_h, [label], header_font)  # [hh, w, 3] uint8
        header_t = (
            torch.from_numpy(header).float().div(255.0).permute(2, 0, 1).unsqueeze(1).repeat(1, t_ref, 1, 1)
        )  # [3, T, hh, w]
        column = torch.cat([header_t, panel], dim=2)  # [3, T, hh+h, w]
        if i > 0:
            columns.append(sep_col)
        columns.append(column)

    row = torch.cat(columns, dim=3)  # [3, T, hh+h, W_total]

    if scene_caption:
        w_total = row.shape[3]
        wrapped = textwrap.wrap(scene_caption, width=max(20, w_total // (caption_font // 2))) or [""]
        cap_h = (caption_font + 4) * len(wrapped) + 10
        cap = _text_strip(w_total, cap_h, wrapped, caption_font)
        cap_t = torch.from_numpy(cap).float().div(255.0).permute(2, 0, 1).unsqueeze(1).repeat(1, t_ref, 1, 1)
        row = torch.cat([row, cap_t], dim=2)

    # h.264 requires even H and W — trim a stray last row/column if needed.
    row = row[:, :, : row.shape[2] - (row.shape[2] % 2), : row.shape[3] - (row.shape[3] % 2)]
    return row.clamp(0.0, 1.0)
